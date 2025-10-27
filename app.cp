# ----------------- safe app header (replace your current top-of-file) -----------------
import os
import streamlit as st
from tempfile import NamedTemporaryFile

# ----------------- 兼容性导入 ChatOpenAI / OpenAIEmbeddings -----------------
# 这段一次性处理各种 langchain 版本 / shim
ChatOpenAI = None
OpenAIEmbeddings = None

# 尝试多种可能的导入路径（按优先级）
try:
    # 新版 langchain（1.x）常见位置
    from langchain.chat_models import ChatOpenAI
    from langchain.embeddings import OpenAIEmbeddings
except Exception:
    try:
        # 有些旧版或变体
        from langchain.llms import OpenAI as _OpenAI
        def ChatOpenAI(*a, **kw):
            return _OpenAI(*a, **kw)
        from langchain.embeddings.openai import OpenAIEmbeddings
    except Exception:
        try:
            # langchain_openai shim
            from langchain_openai import ChatOpenAI, OpenAIEmbeddings
        except Exception:
            try:
                # langchain_community shim
                from langchain_community.chat_models import ChatOpenAI
                from langchain_community.embeddings import OpenAIEmbeddings
            except Exception as e:
                raise ImportError(
                    "无法导入 ChatOpenAI/OpenAIEmbeddings。"
                    "请确认在当前虚拟环境中安装了兼容的 langchain 或 langchain_openai。"
                    f"（原始错误：{e}）"
                )

# 其余常用导入（如果你用到 Chroma / loaders / text splitter）
try:
    from langchain.vectorstores import Chroma
    from langchain.document_loaders import PyPDFLoader, TextLoader
    from langchain.text_splitter import CharacterTextSplitter
    from langchain.chains import ConversationalRetrievalChain
    from langchain.schema import Document, SystemMessage, HumanMessage
except Exception:
    # 某些项目使用 langchain_community，保留回退
    try:
        from langchain_community.vectorstores import Chroma
        from langchain_community.document_loaders import PyPDFLoader, TextLoader
    except Exception:
        pass
# --------------------------------------------------------------------------------------



st.set_page_config(page_title="RAG 챗봇 (YourName)", layout="wide")

# Sidebar / settings
st.sidebar.title("设置与说明")
st.sidebar.markdown(
    """
- 请在此输入你的 OpenAI API Key（或在 Streamlit Cloud 的 Secrets 中设置 `OPENAI_API_KEY`）
- 支持 PDF/TXT 文件上传作为知识源
"""
)

api_key = st.sidebar.text_input("OPENAI API Key (不推荐直接写在代码里)", type="password")
if api_key:
    os.environ["OPENAI_API_KEY"] = api_key

chunk_size = st.sidebar.number_input("Chunk size (字符数)", min_value=200, max_value=4000, value=1000, step=100)
chunk_overlap = st.sidebar.number_input("Chunk overlap (字符数)", min_value=0, max_value=1000, value=200, step=50)
k = st.sidebar.number_input("检索 top-k", min_value=1, max_value=20, value=3)
model_name = st.sidebar.selectbox("LLM 模型", ["gpt-4o-mini", "gpt-4o", "gpt-4o-mini-instruct"], index=0)
temperature = st.sidebar.slider("Temperature", min_value=0.0, max_value=1.0, value=0.0, step=0.1)

st.title("🧠 RAG 챗봇 (基于上传文件) — YourName")
st.markdown("上传 PDF 或 TXT 文件作为知识源，然后在下方输入问题。")

uploaded_files = st.file_uploader("上传文件 (支持多文件: PDF/TXT)", type=["pdf", "txt"], accept_multiple_files=True)

if "vectorstore" not in st.session_state:
    st.session_state["vectorstore"] = None
    st.session_state["chat_history"] = []

def load_and_index(files):
    """
    1) 把上传的文件写成临时文件
    2) 以 PyPDFLoader 或 TextLoader 加载
    3) 分割文本为 chunks
    4) 创建 embeddings 实例并用 Chroma.from_documents 建立向量库（本地持久化）
    返回 (vectorstore, n_chunks) 或 (None, 0) 在失败时
    """
    docs = []
    for f in files:
        try:
            tmp = NamedTemporaryFile(delete=False, suffix=os.path.splitext(f.name)[1])
            tmp.write(f.getbuffer())
            tmp.flush()
            tmp.close()
            if f.name.lower().endswith(".pdf"):
                loader = PyPDFLoader(tmp.name)
                pages = loader.load_and_split()
                docs.extend(pages)
            else:
                loader = TextLoader(tmp.name, encoding="utf-8")
                docs.extend(loader.load_and_split())
        except Exception as e:
            # 忽略单个文件错误
            st.warning(f"加载文件 {f.name} 出错：{e}")
        finally:
            try:
                os.unlink(tmp.name)
            except Exception:
                pass

    if not docs:
        return None, 0

    # split text into chunks
    text_splitter = CharacterTextSplitter(separator="\n\n", chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    split_docs = []
    for d in docs:
        pieces = text_splitter.split_text(d.page_content)
        for p in pieces:
            split_docs.append(Document(page_content=p))

    # create embeddings instance
    try:
        emb = OpenAIEmbeddings()
    except Exception as e:
        st.error(f"创建 embeddings 失败: {e}")
        return None, 0

    # try to use Chroma with local disk persistence if available
    try:
        if ChromaSettings is not None:
            client_settings = ChromaSettings(chroma_db_impl="duckdb+parquet", persist_directory="./chroma_db")
            vs = Chroma.from_documents(documents=split_docs, embedding=emb, persist_directory="./chroma_db", client_settings=client_settings)
        else:
            # fallback: simple from_documents without explicit settings (可能仍然成功)
            vs = Chroma.from_documents(documents=split_docs, embedding=emb)
        return vs, len(split_docs)
    except Exception as e:
        st.error(f"向量库创建失败（Chroma），错误: {e}")
        return None, 0

def generate_response(query_text, vectorstore):
    """简单检索 + 生成：拼 top docs -> prompt -> 使用 OpenAI 同步调用"""
    docs_list = vectorstore.similarity_search(query_text, k=k)
    docs = ""
    for i, doc in enumerate(docs_list):
        # 每个 doc 取片段
        docs += f"\n\n[{i+1}]: {doc.page_content}\n"

    prompt = f"请基于以下文档回答用户问题。文档内容: {docs}\n\n用户问题: {query_text}"

    # 使用 langchain 的 OpenAI wrapper（与 langchain.llms.OpenAI 兼容）
    try:
        llm = OpenAI(model=model_name, temperature=temperature)  # 注意用 model 参数
        response = llm(prompt)
        return response
    except Exception as e:
        st.error(f"调用 LLM 失败: {e}")
        return "调用模型失败，请检查 API key 与网络。"

# 索引按钮
if st.button("🔃 索引并建立向量库 (Index)"):
    if not uploaded_files:
        st.warning("请先上传至少一个 PDF 或 TXT 文件。")
    else:
        with st.spinner("正在处理文件并建立向量数据库..."):
            vs, n_chunks = load_and_index(uploaded_files)
            if vs:
                st.session_state["vectorstore"] = vs
                st.success(f"索引完成：共 {n_chunks} 个 chunk 已建立索引。")
            else:
                st.error("建立向量库失败，请检查上面的错误提示。")

if st.session_state.get("vectorstore"):
    st.info("向量库已创建 — 可以开始问答")
else:
    st.info("尚未建立索引（请上传文件并点击 Index）")

# 问答区
st.subheader("问答区")
query = st.text_input("输入你的问题：", key="input_query")

if st.button("提问 (Ask)"):
    if not query:
        st.warning("请输入问题。")
    elif not st.session_state.get("vectorstore"):
        st.warning("请先上传文件并建立索引。")
    else:
        try:
            retriever = st.session_state["vectorstore"].as_retriever(search_type="similarity", search_kwargs={"k": k})
            # 使用 OpenAI 作为 llm
            llm = OpenAI(model=model_name, temperature=temperature)
            chain = ConversationalRetrievalChain.from_llm(llm=llm, retriever=retriever, return_source_documents=True)
            res = chain({"question": query, "chat_history": st.session_state.get("chat_history", [])})
            answer = res.get("answer", "") if isinstance(res, dict) else str(res)
            src_docs = res.get("source_documents", []) if isinstance(res, dict) else []
            st.session_state.setdefault("chat_history", []).append((query, answer))
            st.markdown("**回答：**")
            st.write(answer)
            if src_docs:
                st.markdown("**命中片段 (来源示例)：**")
                for i, d in enumerate(src_docs[:k]):
                    st.markdown(f"- 片段 {i+1}：{d.page_content[:600]}...")
        except Exception as e:
            st.error(f"问答过程出错: {e}")

# 对话历史显示
if st.session_state.get("chat_history"):
    st.subheader("对话历史")
    for i, (q, a) in enumerate(reversed(st.session_state["chat_history"])):
        st.markdown(f"**Q{i+1}:** {q}")
        st.markdown(f"**A{i+1}:** {a}")
