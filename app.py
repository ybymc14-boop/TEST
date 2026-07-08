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
    # 优先使用 langchain_community（新推荐方式）
    from langchain_community.chat_models import ChatOpenAI
    from langchain_community.embeddings import OpenAIEmbeddings
except Exception:
    try:
        # 其次尝试 langchain_openai（单独安装的包）
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    except Exception:
        try:
            # 旧版 langchain（已弃用但保留兼容）
            from langchain.chat_models import ChatOpenAI
            from langchain.embeddings import OpenAIEmbeddings
        except Exception:
            try:
                # 有些旧版或变体
                from langchain.llms import OpenAI as _OpenAI
                def ChatOpenAI(*a, **kw):
                    return _OpenAI(*a, **kw)
                from langchain.embeddings.openai import OpenAIEmbeddings
            except Exception as e:
                raise ImportError(
                    "无法导入 ChatOpenAI/OpenAIEmbeddings。"
                    "请确认在当前虚拟环境中安装了兼容的 langchain 或 langchain_openai。"
                    f"（原始错误：{e}）"
                )

# 其余常用导入（如果你用到 Chroma / loaders / text splitter）
CharacterTextSplitter = None
try:
    # 优先使用 langchain_community（新推荐方式）
    from langchain_community.vectorstores import Chroma
    from langchain_community.document_loaders import PyPDFLoader, TextLoader
    from langchain_community.text_splitter import CharacterTextSplitter
    from langchain_community.chains import ConversationalRetrievalChain
    from langchain_community.schema import Document, SystemMessage, HumanMessage
except Exception:
    try:
        # 回退到旧版 langchain（已弃用但保留兼容）
        from langchain.vectorstores import Chroma
        from langchain.document_loaders import PyPDFLoader, TextLoader
        from langchain.text_splitter import CharacterTextSplitter
        from langchain.chains import ConversationalRetrievalChain
        from langchain.schema import Document, SystemMessage, HumanMessage
    except Exception as e:
        # 如果所有导入都失败，提供明确的错误信息
        raise ImportError(
            "无法导入 CharacterTextSplitter 等关键组件。"
            "请安装 langchain_community: pip install langchain_community"
            f"（原始错误：{e}）"
        )

# --------------------------------------------------------------------------------------



st.set_page_config(page_title="RAG 챗봇 (YourName)", layout="wide")

# Sidebar / settings
st.sidebar.title("设置与说明")
st.sidebar.markdown(
    """
- 请在此输入你的 API 配置信息
- 支持 PDF/TXT 文件上传作为知识源
- 支持 OpenAI 兼容的 API 服务
"""
)

api_key = st.sidebar.text_input("API Key/Token", type="password")
if api_key:
    os.environ["OPENAI_API_KEY"] = api_key

api_base = st.sidebar.text_input("API Base URL (可选)", placeholder="https://api.openai.com/v1 或 ModelScope API 端点")
if api_base:
    os.environ["OPENAI_API_BASE"] = api_base

chunk_size = st.sidebar.number_input("Chunk size (字符数)", min_value=200, max_value=4000, value=1000, step=100)
chunk_overlap = st.sidebar.number_input("Chunk overlap (字符数)", min_value=0, max_value=1000, value=200, step=50)
k = st.sidebar.number_input("检索 top-k", min_value=1, max_value=20, value=3)
embedding_model = st.sidebar.text_input("Embedding 模型", value="text-embedding-3-small")

model_name = st.sidebar.selectbox("LLM 模型", ["gpt-4o-mini", "gpt-4o", "gpt-4o-mini-instruct", "deepseek-ai/DeepSeek-V3.2-Exp"], index=0)
temperature = st.sidebar.slider("Temperature", min_value=0.0, max_value=1.0, value=0.0, step=0.1)


# 模式选择：RAG 或 普通聊天
mode = st.sidebar.selectbox("对话模式", ["RAG 问答", "普通聊天"], index=0)

st.title("🧠 RAG 챗봇  — LLY")
st.markdown("上传 PDF 或 TXT 文件作为知识源，然后在下方输入问题。")

uploaded_files = st.file_uploader("上传文件 (支持多文件: PDF/TXT)", type=["pdf", "txt"], accept_multiple_files=True)

if "vectorstore" not in st.session_state:
    st.session_state["vectorstore"] = None
    st.session_state["chat_history"] = []
if "chat_history_normal" not in st.session_state:
    st.session_state["chat_history_normal"] = []

# 加载已有向量数据库的函数
def load_existing_vectorstore(embedding_model, api_key=None):
    """加载已存在的向量数据库"""
    try:
        import chromadb
        from chromadb.config import Settings
        from langchain.schema import Document
        from typing import List
        import os
        import glob

        # 查找可能的 Chroma 数据库目录
        chroma_paths = ["./chroma_db"]
        temp_dirs = glob.glob("./chroma_*") if embedding_model == "Qwen/Qwen3-Embedding-8B" else []

        # 合并所有可能的路径
        all_paths = chroma_paths + temp_dirs

        for chroma_path in all_paths:
            if os.path.exists(chroma_path):
                try:
                    # 创建嵌入实例
                    if embedding_model == "Qwen/Qwen3-Embedding-8B":
                        embeddings_kwargs = {
                            "model": embedding_model,
                            "chunk_size": 1,
                            "max_retries": 3
                        }
                        if os.environ.get("OPENAI_API_BASE"):
                            embeddings_kwargs["openai_api_base"] = os.environ["OPENAI_API_BASE"]
                        if api_key:
                            embeddings_kwargs["openai_api_key"] = api_key
                        emb = OpenAIEmbeddings(**embeddings_kwargs)
                    else:
                        embeddings_kwargs = {"model": embedding_model}
                        if os.environ.get("OPENAI_API_BASE"):
                            embeddings_kwargs["openai_api_base"] = os.environ["OPENAI_API_BASE"]
                        emb = OpenAIEmbeddings(**embeddings_kwargs)

                    # 尝试连接到现有数据库
                    if "temp_" in chroma_path:
                        # 临时目录使用 PersistentClient
                        client = chromadb.PersistentClient(path=chroma_path, settings=Settings(anonymized_telemetry=False))
                    else:
                        # 标准目录
                        client = chromadb.PersistentClient(path=chroma_path, settings=Settings(anonymized_telemetry=False))

                    # 获取集合
                    collection = client.get_collection("documents")

                    # 创建兼容的向量存储包装器
                    class CompatibleVectorStore:
                        def __init__(self, collection, embedding_fn, chroma_path):
                            self.collection = collection
                            self.embedding_fn = embedding_fn
                            self.chroma_path = chroma_path

                        def similarity_search(self, query, k=3):
                            try:
                                query_embedding = self.embedding_fn.embed_query(query)
                                results = self.collection.query(
                                    query_embeddings=[query_embedding],
                                    n_results=k
                                )

                                documents = []
                                if results.get('documents') and results['documents'][0]:
                                    for doc_text in results['documents'][0]:
                                        documents.append(Document(page_content=doc_text))

                                return documents
                            except Exception as search_error:
                                st.error(f"搜索失败: {search_error}")
                                return []

                        def as_retriever(self, search_type="similarity", search_kwargs=None):
                            if search_kwargs is None:
                                search_kwargs = {"k": 3}

                            from langchain.schema import BaseRetriever

                            # 简化的检索器，避免循环引用问题
                            class CustomRetriever(BaseRetriever):
                                def __init__(self, vector_store, search_kwargs=None):
                                    # 直接调用父类初始化，跳过 Pydantic 验证
                                    BaseRetriever.__init__(self)
                                    self._vector_store = vector_store
                                    self._search_kwargs = search_kwargs or {"k": 3}

                                def _get_relevant_documents(self, query: str) -> List[Document]:
                                    return self._vector_store.similarity_search(query, **self._search_kwargs)

                                async def _aget_relevant_documents(self, query: str) -> List[Document]:
                                    return self._get_relevant_documents(query)

                            return CustomRetriever(self, search_kwargs)

                        def persist(self):
                            pass

                    vs = CompatibleVectorStore(collection, emb, chroma_path)

                    # 测试一下是否可以正常工作
                    test_result = vs.similarity_search("测试", k=1)
                    if test_result:
                        return vs, f"成功加载向量数据库: {chroma_path}"

                except Exception as e:
                    st.warning(f"尝试加载 {chroma_path} 失败: {e}")
                    continue

        return None, "未找到可用的向量数据库"

    except Exception as e:
        return None, f"加载向量数据库失败: {e}"

def load_and_index(files):
    """
    1) 把上传的文件写成临时文件
    2) 以 PyPDFLoader 或 TextLoader 加载
    3) 分割文本为 chunks
    4) 创建 embeddings 实例并用 Chroma.from_documents 建立向量库（本地持久化）
    返回 (vectorstore, n_chunks) 或 (None, 0) 在失败时
    """
    import os  # 确保在函数内部可以访问 os 模块
    docs = []
    for f in files:
        tmp = None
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
            if tmp and tmp.name:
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
        if embedding_model == "Qwen/Qwen3-Embedding-8B":
            # 对于 Qwen3-Embedding-8B，使用 ModelScope API (OpenAI兼容格式)
            # 限制批量大小来避免索引错误
            embeddings_kwargs = {
                "model": embedding_model,
                "chunk_size": 1,  # 逐个处理避免批量错误
                "max_retries": 3
            }
            # 使用 OpenAI API base URL 作为 ModelScope API 端点
            if os.environ.get("OPENAI_API_BASE"):
                embeddings_kwargs["openai_api_base"] = os.environ["OPENAI_API_BASE"]
            if api_key:  # 使用用户输入的 API key
                embeddings_kwargs["openai_api_key"] = api_key
            emb = OpenAIEmbeddings(**embeddings_kwargs)
        else:
            # 对于 OpenAI 模型，使用 OpenAI embeddings
            embeddings_kwargs = {"model": embedding_model}
            if os.environ.get("OPENAI_API_BASE"):
                embeddings_kwargs["openai_api_base"] = os.environ["OPENAI_API_BASE"]
            emb = OpenAIEmbeddings(**embeddings_kwargs)
    except Exception as e:
        st.error(f"创建 embeddings 失败: {e}")
        return None, 0

    # try to use Chroma with local disk persistence if available
    try:
        # 调试信息：检查文档和嵌入
        st.info(f"准备创建向量库 - 文档数量: {len(split_docs)}")

        # 测试单个文档的嵌入
        if split_docs:
            test_text = split_docs[0].page_content[:100]  # 取前100字符测试
            st.info(f"测试嵌入文本: {test_text}...")
            try:
                test_embedding = emb.embed_query(test_text)
                st.info(f"嵌入测试成功 - 向量维度: {len(test_embedding)}")
            except Exception as embed_error:
                st.error(f"嵌入测试失败: {embed_error}")
                return None, 0

        # 清理可能的损坏数据库文件
        import shutil
        import os
        chroma_path = "./chroma_db"
        if os.path.exists(chroma_path):
            try:
                shutil.rmtree(chroma_path)
                st.info("清理了旧的 Chroma 数据库文件")
            except Exception as cleanup_error:
                st.warning(f"清理旧数据库文件失败: {cleanup_error}")

        # 清理临时文件
        import glob
        temp_dirs = glob.glob("./temp_chroma_*")
        for temp_dir in temp_dirs:
            try:
                shutil.rmtree(temp_dir)
            except Exception:
                pass

        # 使用持久化模式创建 Chroma 数据库
        try:
            # 首先清理可能存在的 Chroma 实例
            import chromadb
            from chromadb.config import Settings

            # 强制清理全局实例
            try:
                import gc
                # 清理可能的旧引用
                gc.collect()
            except Exception:
                pass

            # 使用标准的持久化目录
            chroma_path = "./chroma_db"

            # 确保目录存在
            os.makedirs(chroma_path, exist_ok=True)

            # 创建持久化客户端实例
            try:
                client = chromadb.PersistentClient(
                    path=chroma_path,
                    settings=Settings(
                        anonymized_telemetry=False,
                        allow_reset=True
                    )
                )
                st.info(f"使用持久化目录: {chroma_path}")
            except Exception as e1:
                # 如果持久化客户端失败，尝试内存客户端作为后备
                st.warning(f"持久化客户端失败，尝试内存客户端: {e1}")
                try:
                    client = chromadb.Client(Settings(
                        anonymized_telemetry=False,
                        allow_reset=True
                    ))
                    chroma_path = None  # 内存模式
                except Exception as e2:
                    raise Exception(f"无法创建 Chroma 客户端: 持久化失败({e1}), 内存客户端失败({e2})")

            # 清理现有集合
            try:
                client.delete_collection("documents")
                st.info("清理了旧的集合")
            except Exception:
                pass  # 集合可能不存在

            # 创建新集合
            collection = client.get_or_create_collection(
                name="documents",
                metadata={"description": "RAG documents"}
            )
            st.info("创建了新的文档集合")

            # 逐个添加文档
            added_count = 0
            for i, doc in enumerate(split_docs):
                try:
                    # 使用单个嵌入避免批量错误
                    embedding = emb.embed_query(doc.page_content)
                    collection.add(
                        embeddings=[embedding],
                        documents=[doc.page_content],
                        ids=[f"doc_{i}"]
                    )
                    added_count += 1
                except Exception as add_error:
                    st.warning(f"添加文档 {i} 失败，跳过: {add_error}")
                    continue

            if added_count == 0:
                raise Exception("没有成功添加任何文档")

            # 创建兼容 LangChain 的向量存储包装器
            class CompatibleVectorStore:
                def __init__(self, collection, embedding_fn, temp_dir=None):
                    self.collection = collection
                    self.embedding_fn = embedding_fn
                    self.temp_dir = temp_dir

                def similarity_search(self, query, k=3):
                    try:
                        query_embedding = self.embedding_fn.embed_query(query)
                        results = self.collection.query(
                            query_embeddings=[query_embedding],
                            n_results=k
                        )

                        from langchain.schema import Document
                        documents = []
                        if results.get('documents') and results['documents'][0]:
                            for doc_text in results['documents'][0]:
                                documents.append(Document(page_content=doc_text))

                        return documents
                    except Exception as search_error:
                        st.error(f"搜索失败: {search_error}")
                        return []

                def as_retriever(self, search_type="similarity", search_kwargs=None):
                    if search_kwargs is None:
                        search_kwargs = {"k": 3}
                    # 返回一个真正的 Retriever 对象
                    from langchain.schema import BaseRetriever
                    from langchain.schema import Document
                    from typing import List
                    import asyncio

                    # 简化的检索器，避免循环引用问题
                    class CustomRetriever(BaseRetriever):
                        def __init__(self, vector_store, search_kwargs=None):
                            # 直接调用父类初始化，跳过 Pydantic 验证
                            BaseRetriever.__init__(self)
                            self._vector_store = vector_store
                            self._search_kwargs = search_kwargs or {"k": 3}

                        def _get_relevant_documents(self, query: str) -> List[Document]:
                            return self._vector_store.similarity_search(query, **self._search_kwargs)

                        async def _aget_relevant_documents(self, query: str) -> List[Document]:
                            return self._get_relevant_documents(query)

                    return CustomRetriever(self, search_kwargs)

                def persist(self):
                    # 持久化到临时目录
                    pass

                def __del__(self):
                    # 清理临时目录
                    if self.temp_dir:
                        try:
                            import shutil
                            shutil.rmtree(self.temp_dir, ignore_errors=True)
                        except Exception:
                            pass

            compatible_vs = CompatibleVectorStore(collection, emb, chroma_path)
            st.info(f"向量库创建成功，已添加 {added_count} 个文档")
            if chroma_path:
                st.success(f"ChromaDB 已保存到: {chroma_path}")
            return compatible_vs, added_count

        except Exception as chroma_error:
            st.error(f"Chroma 向量库创建完全失败: {chroma_error}")
            return None, 0

    except Exception as e:
        st.error(f"向量库创建失败（Chroma），错误: {e}")
        st.error(f"错误类型: {type(e).__name__}")
        # 提供更详细的调试信息
        import traceback
        st.error(f"详细错误信息: {traceback.format_exc()}")
        return None, 0

def generate_response(query_text, vectorstore):
    """简单检索 + 生成：拼 top docs -> prompt -> 使用 OpenAI 同步调用"""
    docs_list = vectorstore.similarity_search(query_text, k=k)
    docs = ""
    for i, doc in enumerate(docs_list):
        # 每个 doc 取片段
        docs += f"\n\n[{i+1}]: {doc.page_content}\n"

    prompt = f"请基于以下文档回答用户问题。文档内容: {docs}\n\n用户问题: {query_text}"

    # 使用 langchain 的 ChatOpenAI wrapper
    try:
        # 支持自定义 API base URL
        llm_kwargs = {"model": model_name, "temperature": temperature}
        if os.environ.get("OPENAI_API_BASE"):
            llm_kwargs["openai_api_base"] = os.environ["OPENAI_API_BASE"]
        llm = ChatOpenAI(**llm_kwargs)
        response = llm(prompt)
        return response
    except Exception as e:
        st.error(f"调用 LLM 失败: {e}")
        return "调用模型失败，请检查 API key 与网络。"

# 索引按钮
col1, col2 = st.columns([2, 1])
with col1:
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

with col2:
    if st.button("📂 加载已有向量库"):
        with st.spinner("正在搜索并加载已有向量数据库..."):
            vs, message = load_existing_vectorstore(embedding_model, api_key)
            if vs:
                st.session_state["vectorstore"] = vs
                st.success(message)
            else:
                st.error(f"加载失败: {message}")

# 向量库状态显示
if st.session_state.get("vectorstore"):
    st.info("✅ 向量库已就绪 — 可以开始问答")
else:
    st.info("⏳ 尚未建立索引（请上传文件并点击 Index，或加载已有向量库）")

# 问答区
st.subheader("问答区")

query = st.text_input("输入你的问题：", key="input_query")

if st.button("提问 (Ask)"):
    if not query:
        st.warning("请输入问题。")
    elif mode == "RAG 问答":
        if not st.session_state.get("vectorstore"):
            st.warning("请先上传文件并建立索引。")
        else:
            try:
                retriever = st.session_state["vectorstore"].as_retriever(search_type="similarity", search_kwargs={"k": k})
                llm_kwargs = {"model": model_name, "temperature": temperature}
                if os.environ.get("OPENAI_API_BASE"):
                    llm_kwargs["openai_api_base"] = os.environ["OPENAI_API_BASE"]
                llm = ChatOpenAI(**llm_kwargs)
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
    elif mode == "普通聊天":
        try:
            from openai import OpenAI
            client = OpenAI(
                base_url=os.environ.get("OPENAI_API_BASE", "https://api-inference.modelscope.cn/v1"),
                api_key=api_key or "ms-d951f479-8d2a-4fdc-a715-d34282002cb4",
            )
            response = client.chat.completions.create(
                model="deepseek-ai/DeepSeek-V3.2-Exp",
                messages=[{"role": "user", "content": query}],
                stream=True
            )
            done_reasoning = False
            answer_chunks = ""
            reasoning_chunks = ""
            for chunk in response:
                reasoning_chunk = getattr(chunk.choices[0].delta, "reasoning_content", "")
                answer_chunk = getattr(chunk.choices[0].delta, "content", "")
                if reasoning_chunk:
                    reasoning_chunks += reasoning_chunk
                elif answer_chunk:
                    if not done_reasoning:
                        answer_chunks += "\n\n === Final Answer ===\n"
                        done_reasoning = True
                    answer_chunks += answer_chunk
            st.session_state["chat_history_normal"].append((query, reasoning_chunks + answer_chunks))
            st.markdown("**回答：**")
            st.write(reasoning_chunks + answer_chunks)
        except Exception as e:
            st.error(f"普通聊天调用失败: {e}")

# 对话历史显示
if mode == "RAG 问答" and st.session_state.get("chat_history"):
    st.subheader("对话历史 (RAG)")
    for i, (q, a) in enumerate(reversed(st.session_state["chat_history"])):
        st.markdown(f"**Q{i+1}:** {q}")
        st.markdown(f"**A{i+1}:** {a}")
elif mode == "普通聊天" and st.session_state.get("chat_history_normal"):
    st.subheader("对话历史 (普通聊天)")
    for i, (q, a) in enumerate(reversed(st.session_state["chat_history_normal"])):
        st.markdown(f"**Q{i+1}:** {q}")
        st.markdown(f"**A{i+1}:** {a}")
