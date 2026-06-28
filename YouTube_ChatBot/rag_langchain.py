from langchain_core.runnables import RunnableParallel,RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings , ChatHuggingFace, HuggingFaceEndpoint
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate

# Initialize embedding model
embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="text-generation",
    # max_new_tokens=128,
    temperature=0.5,
    # huggingfacehub_api_token=os.getenv("HF_TOKEN")
)

model = ChatHuggingFace(llm=llm)

# Step 1----Indexing (Documents Ingestion)
video_id = "LPZh9BOjkQs"

try:
    transcript_list = YouTubeTranscriptApi().fetch(video_id, languages=["en"])

    transcript = " ".join(chunk.text for chunk in transcript_list)

    # print(transcript)

except TranscriptsDisabled:
          print("No Caption Available for this video")

# step 1B->Indexing(Chunk Splitter)
splitter =  RecursiveCharacterTextSplitter(chunk_size = 1000, chunk_overlap = 200)
chunks = splitter.create_documents([transcript])

print(len(chunks))


#step 1c & 1d-> Embedding Generation and storing in vector store
vector_store = FAISS.from_documents(chunks, embedding)
vector_store.index_to_docstore_id
vector_store.get_by_ids(['8ac9b335-7557-4aad-85e9-d7491c83ad7c'])

# step 3-- Retrivers--
retrivers = vector_store.as_retriever(search_type="similarity" , search_kwargs = {"k" : 4})


# print(retrivers.invoke('waht is deepmind?'))

# step -3 Augmentation--
prompt  = PromptTemplate(
       template=""""You are a helpful assistant.
                    Answer ONLY from the provided transcript context.
                    If the context is insufficient, just say you don't know.
                    {context}
                    Quesiton : {Question}
                    """,
                    input_variables=['context' , 'Question']
)

question = "is the topic of RAG discussed in this video? if yes then what was discussed"

retrieved_docs = retrivers.invoke(question)

def format_docs(retrieved_docs):
    return "\n\n".join(
        doc.page_content for doc in retrieved_docs
    )

parallel_chain = RunnableParallel(
    {
        "context": retrivers | RunnableLambda(format_docs),
        "Question": RunnablePassthrough(),
    }
)

parser = StrOutputParser()

main_chain = (
    parallel_chain | prompt| model | parser
)

answer = main_chain.invoke(
    "summarize the video in 5 lines"
)

print(answer)