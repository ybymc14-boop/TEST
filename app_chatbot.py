# ----------------- safe app header (replace your current top-of-file) -----------------
import os
import streamlit as st
from tempfile import NamedTemporaryFile
import time

# 自定义CSS样式
def inject_custom_css():
    st.markdown("""
    <style>
    /* 全局样式 */
    .main-header {
        text-align: center;
        padding: 2rem 0;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 10px;
        margin-bottom: 2rem;
    }

    .chat-container {
        max-width: 800px;
        margin: 0 auto;
        padding: 1rem;
    }

    .message-wrapper {
        display: flex;
        margin-bottom: 1rem;
        align-items: flex-start;
    }

    .user-message {
        justify-content: flex-end;
    }

    .bot-message {
        justify-content: flex-start;
    }

    .message-content {
        max-width: 70%;
        padding: 1rem;
        border-radius: 18px;
        margin: 0 0.5rem;
        word-wrap: break-word;
    }

    .user-bubble {
        background: #007bff;
        color: white;
        border-bottom-right-radius: 4px;
    }

    .bot-bubble {
        background: #f1f3f4;
        color: #333;
        border-bottom-left-radius: 4px;
    }

    .avatar {
        width: 40px;
        height: 40px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: bold;
        color: white;
    }

    .user-avatar {
        background: #007bff;
    }

    .bot-avatar {
        background: #28a745;
    }

    .timestamp {
        font-size: 0.8rem;
        color: #666;
        margin-top: 0.25rem;
    }

    .input-container {
        position: sticky;
        bottom: 0;
        background: white;
        padding: 1rem;
        border-top: 1px solid #e9ecef;
        border-radius: 10px;
        box-shadow: 0 -2px 10px rgba(0,0,0,0.1);
    }

    .file-upload-section {
        background: #f8f9fa;
        padding: 1.5rem;
        border-radius: 10px;
        margin-bottom: 1rem;
        border: 2px dashed #dee2e6;
    }

    .status-indicator {
        padding: 0.5rem 1rem;
        border-radius: 20px;
        font-weight: bold;
        text-align: center;
        margin-bottom: 1rem;
    }

    .status-ready {
        background: #d4edda;
        color: #155724;
        border: 1px solid #c3e6cb;
    }

    .status-waiting {
        background: #fff3cd;
        color: #856404;
        border: 1px solid #ffeaa7;
    }

    .control-buttons {
        display: flex;
        gap: 0.5rem;
        margin-bottom: 1rem;
    }

    .control-button {
        flex: 1;
    }

    /* 模式切换按钮样式 */
    .mode-buttons-container {
        margin-bottom: 1.5rem;
    }

    /* 响应式设计 */
    @media (max-width: 768px) {
        .message-content {
            max-width: 85%;
        }
        .chat-container {
            padding: 0.5rem;
        }
    }

    /* 流式输出动画 */
    .typing-indicator {
        display: inline-block;
    }

    .typing-dot {
        display: inline-block;
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #666;
        margin: 0 2px;
        animation: typing 1.4s infinite;
    }

    .typing-dot:nth-child(2) {
        animation-delay: 0.2s;
    }

    .typing-dot:nth-child(3) {
        animation-delay: 0.4s;
    }

    @keyframes typing {
        0%, 60%, 100% {
            transform: translateY(0);
        }
        30% {
            transform: translateY(-10px);
        }
    }
    </style>
    """, unsafe_allow_html=True)

# ----------------- 兼容性导入 ChatOpenAI / OpenAIEmbeddings -----------------
ChatOpenAI = None
OpenAIEmbeddings = None

# 尝试多种可能的导入路径（按优先级）
try:
    from langchain_community.chat_models import ChatOpenAI
    from langchain_community.embeddings import OpenAIEmbeddings
except Exception:
    try:
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    except Exception:
        try:
            from langchain.chat_models import ChatOpenAI
            from langchain.embeddings import OpenAIEmbeddings
        except Exception:
            try:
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

# 其余常用导入
CharacterTextSplitter = None
try:
    from langchain_community.vectorstores import Chroma
    from langchain_community.document_loaders import PyPDFLoader, TextLoader
    from langchain_community.text_splitter import CharacterTextSplitter
    from langchain_community.chains import ConversationalRetrievalChain
    from langchain_community.schema import Document, SystemMessage, HumanMessage
except Exception:
    try:
        from langchain.vectorstores import Chroma
        from langchain.document_loaders import PyPDFLoader, TextLoader
        from langchain.text_splitter import CharacterTextSplitter
        from langchain.chains import ConversationalRetrievalChain
        from langchain.schema import Document, SystemMessage, HumanMessage
    except Exception as e:
        raise ImportError(
            "无法导入 CharacterTextSplitter 等关键组件。"
            "请安装 langchain_community: pip install langchain_community"
            f"（原始错误：{e}）"
        )

# --------------------------------------------------------------------------------------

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
        # 清理可能的损坏数据库文件
        import shutil
        import os
        chroma_path = "./chroma_db"
        if os.path.exists(chroma_path):
            try:
                shutil.rmtree(chroma_path)
            except Exception as cleanup_error:
                st.warning(f"清理旧数据库文件失败: {cleanup_error}")

        # 使用持久化模式创建 Chroma 数据库
        try:
            import chromadb
            from chromadb.config import Settings

            # 强制清理全局实例
            try:
                import gc
                gc.collect()
            except Exception:
                pass

            # 使用标准的持久化目录
            chroma_path = "./chroma_db"

            # 确保目录存在
            os.makedirs(chroma_path, exist_ok=True)

            # 创建持久化客户端实例
            client = chromadb.PersistentClient(
                path=chroma_path,
                settings=Settings(
                    anonymized_telemetry=False,
                    allow_reset=True
                )
            )

            # 清理现有集合
            try:
                client.delete_collection("documents")
            except Exception:
                pass  # 集合可能不存在

            # 创建新集合
            collection = client.get_or_create_collection(
                name="documents",
                metadata={"description": "RAG documents"}
            )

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

                def __del__(self):
                    # 清理临时目录
                    if self.temp_dir:
                        try:
                            import shutil
                            shutil.rmtree(self.temp_dir, ignore_errors=True)
                        except Exception:
                            pass

            compatible_vs = CompatibleVectorStore(collection, emb, chroma_path)
            return compatible_vs, added_count

        except Exception as chroma_error:
            st.error(f"Chroma 向量库创建完全失败: {chroma_error}")
            return None, 0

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

def generate_simple_response(query_text, chat_history=None):
    """普通聊天模式：直接与AI对话，不检索文档"""
    # 构建对话历史
    history_prompt = ""
    if chat_history:
        for i, (q, a) in enumerate(chat_history[-5:]):  # 只使用最近5轮对话
            history_prompt += f"用户: {q}\n助手: {a}\n"

    prompt = f"""你是一个智能助手，请友好地回答用户的问题。
{history_prompt}
用户: {query_text}
助手:"""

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

# 页面配置
st.set_page_config(
    page_title="智能聊天助手",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 注入自定义CSS
inject_custom_css()

# 侧边栏 - 配置区域
with st.sidebar:
    st.markdown("## ⚙️ 配置设置")

    # API配置
    st.markdown("### 🔑 API配置")
    api_key = st.text_input("API Key", type="password", help="输入您的API密钥")
    if api_key:
        os.environ["OPENAI_API_KEY"] = api_key

    api_base = st.text_input("API Base URL",
                            placeholder="https://api.openai.com/v1",
                            help="API基础地址，支持OpenAI兼容接口")
    if api_base:
        os.environ["OPENAI_API_BASE"] = api_base

    # 模型配置
    st.markdown("### 🤖 模型配置")
    model_name = st.selectbox("选择LLM模型",
                            ["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo", "deepseek-ai/DeepSeek-V3.2-Exp"],
                            index=0)
    embedding_model = st.text_input("Embedding模型", value="text-embedding-3-small")
    temperature = st.slider("Temperature", min_value=0.0, max_value=2.0, value=0.7, step=0.1)

    # RAG配置
    st.markdown("### 🔍 RAG配置")
    chunk_size = st.number_input("文本块大小", min_value=200, max_value=4000, value=1000, step=100)
    chunk_overlap = st.number_input("文本块重叠", min_value=0, max_value=500, value=200, step=50)
    k = st.number_input("检索文档数量", min_value=1, max_value=10, value=3, step=1)

    # 高级选项
    with st.expander("🔧 高级选项"):
        debug_mode = st.checkbox("调试模式", help="显示详细的技术信息")
        auto_clear_history = st.checkbox("自动清除历史", help="每次对话开始时清除历史记录")

# 主界面 - 聊天区域
col_chat, col_config = st.columns([3, 1])

with col_chat:
    # 主标题
    st.markdown("""
    <div class="main-header">
        <h1>🤖 智能聊天助手</h1>
        <p>支持普通聊天和基于文档的智能问答</p>
    </div>
    """, unsafe_allow_html=True)

    # 模式切换按钮 - 使用Streamlit原生组件
    col1, col2 = st.columns([1, 1])
    with col1:
        if st.button("💬 普通聊天", use_container_width=True,
                    disabled=st.session_state.get("chat_mode") == "simple"):
            st.session_state["chat_mode"] = "simple"
            st.rerun()
    with col2:
        if st.button("📚 RAG模式", use_container_width=True,
                    disabled=st.session_state.get("chat_mode") == "rag"):
            st.session_state["chat_mode"] = "rag"
            st.rerun()

    # 状态指示器
    current_mode = st.session_state.get("chat_mode", "simple")
    if current_mode == "simple":
        st.markdown("""
        <div class="status-indicator status-ready">
            💬 普通聊天模式 - 直接与AI对话
        </div>
        """, unsafe_allow_html=True)
    else:  # RAG模式
        if st.session_state.get("vectorstore"):
            st.markdown("""
            <div class="status-indicator status-ready">
                📚 RAG模式 - 向量库已就绪，可以基于文档问答
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="status-indicator status-waiting">
                📚 RAG模式 - 请上传文件并建立索引
            </div>
            """, unsafe_allow_html=True)

    # 文件上传区域 - 只在RAG模式下显示
    if current_mode == "rag":
        st.markdown("""
        <div class="file-upload-section">
            <h3>📁 文件上传</h3>
            <p>上传PDF或TXT文件作为知识库</p>
        </div>
        """, unsafe_allow_html=True)

        uploaded_files = st.file_uploader(
            "选择文件",
            type=["pdf", "txt"],
            accept_multiple_files=True,
            help="支持PDF和TXT格式文件"
        )
    else:
        uploaded_files = None

    # 控制按钮 - 只在RAG模式下显示
    if current_mode == "rag":
        col_index, col_load, col_clear = st.columns([2, 2, 1])

        with col_index:
            if st.button("🔃 建立索引", use_container_width=True):
                if not uploaded_files:
                    st.warning("请先上传文件")
                else:
                    with st.spinner("正在处理文件并建立向量数据库..."):
                        vs, n_chunks = load_and_index(uploaded_files)
                        if vs:
                            st.session_state["vectorstore"] = vs
                            st.success(f"索引完成：共 {n_chunks} 个 chunk 已建立索引。")
                        else:
                            st.error("建立向量库失败，请检查上面的错误提示。")

        with col_load:
            if st.button("📂 加载索引", use_container_width=True):
                with st.spinner("正在加载已有向量数据库..."):
                    vs, message = load_existing_vectorstore(embedding_model, api_key)
                    if vs:
                        st.session_state["vectorstore"] = vs
                        st.success(message)
                    else:
                        st.error(f"加载失败: {message}")

        with col_clear:
            if st.button("🗑️", use_container_width=True, help="清除所有数据"):
                if st.session_state.get("vectorstore"):
                    del st.session_state["vectorstore"]
                if st.session_state.get("chat_history"):
                    del st.session_state["chat_history"]
                st.success("已清除所有数据")
                st.rerun()

    # 聊天历史显示
    if st.session_state.get("chat_history"):
        st.markdown("### 💬 对话历史")

        for i, (question, answer) in enumerate(st.session_state["chat_history"]):
            # 用户消息
            st.markdown(f"""
            <div class="message-wrapper user-message">
                <div class="message-content user-bubble">
                    <strong>您:</strong> {question}
                    <div class="timestamp">用户问题</div>
                </div>
                <div class="avatar user-avatar">👤</div>
            </div>
            """, unsafe_allow_html=True)

            # 机器人回复
            st.markdown(f"""
            <div class="message-wrapper bot-message">
                <div class="avatar bot-avatar">🤖</div>
                <div class="message-content bot-bubble">
                    <strong>助手:</strong> {answer}
                    <div class="timestamp">AI回复</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

    # 聊天输入区域
    if current_mode == "simple":
        input_placeholder = "💭 开始聊天吧..."
        spinner_text = "🤔 正在思考..."
    else:
        input_placeholder = "💭 输入您的问题..."
        spinner_text = "🤔 正在分析文档并生成回答..."

    st.markdown(f"""
    <div class="input-container">
        <h3>{input_placeholder.split('...')[0]}</h3>
    </div>
    """, unsafe_allow_html=True)

    # 使用chat_input替代text_input
    if question := st.chat_input(input_placeholder):
        # 显示用户问题
        st.markdown(f"""
        <div class="message-wrapper user-message">
            <div class="message-content user-bubble">
                <strong>您:</strong> {question}
                <div class="timestamp">刚刚</div>
            </div>
            <div class="avatar user-avatar">👤</div>
        </div>
        """, unsafe_allow_html=True)

        # 根据模式处理回复
        with st.spinner(spinner_text):
            if current_mode == "simple":
                # 普通聊天模式
                try:
                    ai_response = generate_simple_response(question, st.session_state.get("chat_history", []))
                except Exception as e:
                    st.error(f"聊天过程出错: {e}")
                    ai_response = "抱歉，处理您的问题时出现了错误。请稍后重试。"
            else:
                # RAG模式
                if not st.session_state.get("vectorstore"):
                    st.error("请先上传文件并建立索引")
                    ai_response = "RAG模式下需要先上传文档并建立索引才能开始对话。"
                else:
                        try:
                            # 使用 ChatOpenAI 作为 llm，支持自定义 API base URL
                            llm_kwargs = {"model": model_name, "temperature": temperature}
                            if os.environ.get("OPENAI_API_BASE"):
                                llm_kwargs["openai_api_base"] = os.environ["OPENAI_API_BASE"]
                            llm = ChatOpenAI(**llm_kwargs)
                            chain = ConversationalRetrievalChain.from_llm(llm=llm, retriever=retriever, return_source_documents=True)
                            res = chain({"question": question, "chat_history": st.session_state.get("chat_history", [])})
                            ai_response = res.get("answer", "") if isinstance(res, dict) else str(res)
                            src_docs = res.get("source_documents", []) if isinstance(res, dict) else []
                        except Exception as e:
                            st.error(f"问答过程出错: {e}")
                            ai_response = "抱歉，处理您的问题时出现了错误。请检查配置或稍后重试。"
                            src_docs = []

        # 显示AI回复（两种模式共用）
        if 'ai_response' in locals():
            st.markdown(f"""
            <div class="message-wrapper bot-message">
                <div class="avatar bot-avatar">🤖</div>
                <div class="message-content bot-bubble">
                    <strong>助手:</strong> {ai_response}
                    <div class="timestamp">刚刚</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # 保存到历史记录
            st.session_state.setdefault("chat_history", []).append((question, ai_response))

            # 显示相关文档来源（仅RAG模式）
            if current_mode == "rag" and 'src_docs' in locals() and src_docs:
                    st.markdown("### 📚 相关文档来源")
                    for i, doc in enumerate(src_docs[:3]):
                        with st.expander(f"📄 来源文档 {i+1}"):
                            st.text_area("", doc.page_content[:500] + "..." if len(doc.page_content) > 500 else doc.page_content, height=100, disabled=True)

# 右侧信息面板
with col_config:
    st.markdown("### 📊 使用统计")

    if "chat_history" in st.session_state:
        st.metric("对话轮次", len(st.session_state["chat_history"]))
        if st.button("🗑️ 清除对话历史", help="清除所有对话记录", use_container_width=True):
            st.session_state["chat_history"] = []
            st.success("对话历史已清除")
            st.rerun()
    else:
        st.metric("对话轮次", 0)

    if current_mode == "rag":
        if uploaded_files:
            st.metric("上传文件", len(uploaded_files))
        else:
            st.metric("上传文件", 0)

        if st.session_state.get("vectorstore"):
            st.metric("向量库状态", "✅ 已就绪")
        else:
            st.metric("向量库状态", "❌ 未就绪")
    else:
        st.metric("聊天模式", "💬 普通聊天")

    if current_mode == "simple":
        st.markdown("### 📖 使用帮助")
        st.markdown("""
        **普通聊天模式功能:**
        - 💬 智能对话
        - 🤖 AI助手问答
        - 📝 对话历史记录
        - 🔄 模式切换

        使用方法：
        1. 直接在输入框中输入问题
        2. AI会基于其知识回答您
        3. 可以随时切换到RAG模式
        """)
    else:
        st.markdown("### 📖 使用帮助")
        st.markdown("""
        **RAG模式功能:**
        - 📄 PDF文档处理
        - 📝 TXT文本文件
        - 💬 基于文档的智能对话
        - 🔍 语义搜索
        - 🎯 精准回答

        使用方法：
        1. **上传文件**: 选择PDF或TXT文件
        2. **建立索引**: 将文件转换为可搜索的向量数据库
        3. **开始对话**: 输入问题，AI基于文档内容回答
        4. **切换模式**: 可随时切换到普通聊天模式
        """)

    st.markdown("### 🎨 界面特性")
    st.markdown("""
    - 📱 响应式设计
    - 💫 现代化UI
    - ⚡ 实时交互
    - 🎨 美观布局
    - 🔧 灵活配置
    """)

# 初始化session state
if "vectorstore" not in st.session_state:
    st.session_state["vectorstore"] = None
if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []
if "chat_mode" not in st.session_state:
    st.session_state["chat_mode"] = "simple"  # 默认为普通聊天模式

# 页脚
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #666; padding: 1rem;'>"
    "🤖 智能聊天助手 - 基于Streamlit构建 | 支持普通聊天和多种文档格式"
    "</div>",
    unsafe_allow_html=True
)