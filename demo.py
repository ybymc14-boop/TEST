from pdfminer.high_level import extract_pages
from pdfminer.layout import LTTextContainer
 
 
def pdf_extract(filename, min_line_length=1):
 
    paragraphs = []
    buffer = ''
    full_text = ''
 
    for i, page_layout in enumerate(extract_pages(filename)):
        for element in page_layout:
            if isinstance(element, LTTextContainer):
                full_text += element.get_text() + '\n'
 
    lines = full_text.split('\n')
    for text in lines:
        if len(text) >= min_line_length:
            buffer += (' '+text) if not text.endswith('-') else text.strip('-')
        elif buffer:
            paragraphs.append(buffer)
            buffer = ''
    if buffer:
        paragraphs.append(buffer)
    return paragraphs
class MyVectorDBConnector:
    def __init__(self, collection_name, embedding_fn):
        chroma_client = chromadb.Client(Settings(allow_reset=True))
 
        chroma_client.reset()
 
        # 创建一个collection
        self.collection = chroma_client.get_or_create_collection(
            name = collection_name)
        self.embedding_fn = embedding_fn
 
    def add_documents(self, documents):
        '''向 collection 中添加文档与向量'''
        self.collection.add(
            embeddings=self.embedding_fn(documents),
            documents=documents,
            ids=[f"id{i}" for i in range(len(documents))]
        )

    def search(self, query_text, top_n=3):
        # '''检索向量数据库'''
        results = self.collection.query(
            query_embeddings=self.embedding_fn([query_text]),
            n_results=top_n
        )
        return results