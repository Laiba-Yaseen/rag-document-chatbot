from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferWindowMemory
from langchain.prompts import PromptTemplate
import os
from dotenv import load_dotenv

load_dotenv()

SYSTEM_PROMPT = """You are a helpful document assistant. Use the provided context from the uploaded documents to answer questions accurately.

If the answer is not found in the documents, say: "I couldn't find that information in the uploaded documents."
Always be concise and cite which part of the document your answer comes from.

Context:
{context}

Chat History:
{chat_history}

Question: {question}

Answer:"""


class RAGPipeline:
    def __init__(self, vector_manager):
        self.vector_manager = vector_manager
        self.memory = ConversationBufferWindowMemory(
            memory_key="chat_history",
            return_messages=True,
            output_key="answer",
            k=5  # Remember last 5 exchanges
        )
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-1.5-flash",
            google_api_key=os.getenv("GEMINI_API_KEY"),
            temperature=0.3
        )
        self.prompt = PromptTemplate(
            input_variables=["context", "chat_history", "question"],
            template=SYSTEM_PROMPT
        )

    def query(self, question: str) -> dict:
        retriever = self.vector_manager.get_retriever()

        chain = ConversationalRetrievalChain.from_llm(
            llm=self.llm,
            retriever=retriever,
            memory=self.memory,
            combine_docs_chain_kwargs={"prompt": self.prompt},
            return_source_documents=True,
            output_key="answer"
        )

        result = chain.invoke({"question": question})

        # Format source references
        sources = []
        for doc in result.get("source_documents", []):
            meta = doc.metadata
            source_str = meta.get("filename", "Unknown document")
            if "page" in meta:
                source_str += f" — Page {meta['page'] + 1}"
            if source_str not in sources:
                sources.append(source_str)

        return {
            "answer": result["answer"],
            "sources": sources
        }
