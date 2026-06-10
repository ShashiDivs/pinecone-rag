from langchain_pinecone import PineconeVectorStore
from langchain_openai import OpenAIEmbeddings
from config import INDEX_NAME, EMBEDDING_MODEL

class PineconeRetriever:
    def __init__(self, namespace: str):
        self.vectorstore = PineconeVectorStore(
            index_name=INDEX_NAME, 
            embedding=OpenAIEmbeddings(model=EMBEDDING_MODEL),
            namespace=namespace
        )

    def search(self, query: str, k: int = 5):

        docs = self.vectorstore.similarity_search(query, k=k)
        return "\n\n".join([doc.page_content for doc in docs])


