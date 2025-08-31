import os
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain import hub
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_pinecone import PineconeVectorStore
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains.retrieval import create_retrieval_chain
from langchain_core.runnables import RunnablePassthrough


load_dotenv()

def format_docs(docs):
  return "\n\n".join([doc.page_content for doc in docs])


if __name__ == "__main__":
  print("Retrieving ...")

  embeddings = OpenAIEmbeddings()
  llm = ChatOpenAI()

  query = "What is Pinecone in machine learning?"
  # chain = PromptTemplate.from_template(template=query) | llm
  # result = chain.invoke(input = {})
  # print(result.content)

  vectorStore = PineconeVectorStore(
    embedding=embeddings,
    index_name=os.getenv("PINECONE_INDEX_NAME")
  )
  # retrieval_qa_chat_prompt = hub.pull("langchain-ai/retrieval-qa-chat")
  # combine_docs_chain = create_stuff_documents_chain(llm, retrieval_qa_chat_prompt)

  # retrieval_chain = create_retrieval_chain(
  #   retriever=vectorStore.as_retriever(),
  #   combine_docs_chain=combine_docs_chain
  # )

  # result = retrieval_chain.invoke(input = {"input": query})
  # print(result)

  template = """You are an assistant for question-answering tasks. Use the following pieces of retrieved context to answer the question. If you don't know the answer, just say that you don't know. Use three sentences maximum and keep the answer concise. Please add "Thanks for asking" at the end.
  Question: {question} 
  Context: {context} 
  Answer:"""

  custom_rag_prompt = PromptTemplate(template=template)

  rag_chain = (
    {"context": vectorStore.as_retriever() | format_docs, "question": RunnablePassthrough()}
    | custom_rag_prompt
    | llm
  )

  res = rag_chain.invoke(query)
  print(res)
