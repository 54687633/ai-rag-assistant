import os
import re
import streamlit as st
from pydantic import BaseModel, Field
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI

st.set_page_config(page_title="AI & Programming Assistant", page_icon="🌸")

# ==================== 1) الإعدادات ====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")          # فولدر الداتا
DB_DIR = os.path.join(BASE_DIR, "chroma_db")       # مكان حفظ قاعدة Chroma
EMBED_MODEL = "BAAI/bge-small-en-v1.5"             # موديل الـ embeddings
PRIMARY_MODEL = "openai/gpt-oss-120b"              # الموديل الأساسي (Groq)
BACKUP_MODEL = "gemini-3.5-flash-lite"             # الموديل الاحتياطي (Gemini)

# المفاتيح بتيجي من Secrets بتاعة Streamlit، مش مكتوبة في الكود
for key in ["GROQ_API_KEY", "GOOGLE_API_KEY"]:
    if key not in os.environ:
        try:
            os.environ[key] = st.secrets[key]
        except Exception:
            pass

# ==================== 2) قراءة الداتا وتنضيفها وتقطيعها ====================
def clean_text(text):
    """بتشيل علامات العناوين والمسافات والأسطر الفاضية الزيادة"""
    text = re.sub(r"==+\s*(.*?)\s*==+", r"\1", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def load_documents():
    """بتقرأ كل ملفات txt جوه فولدر data: السطر 1 عنوان، السطر 2 رابط، والباقي النص"""
    docs = []
    for folder, _, files in os.walk(DATA_DIR):
        for fname in files:
            if fname.lower().endswith(".txt"):
                with open(os.path.join(folder, fname), encoding="utf-8") as f:
                    parts = f.read().split("\n", 2)
                if len(parts) < 3:
                    continue
                title, url, text = parts
                docs.append(Document(page_content=clean_text(text),
                                     metadata={"title": title.strip(), "url": url.strip()}))
    return docs

def split_documents(docs):
    """بتقطّع كل مقال لقطع 500 حرف، وآخر 100 حرف بيتكرروا في القطعة اللي بعدها"""
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    return splitter.split_documents(docs)

# ==================== 3) الـ Prompts والإجابة المنظمة ====================
class RAGAnswer(BaseModel):
    answer: str = Field(description="The answer, based only on the context")
    found: bool = Field(description="True if the answer is in the context, False otherwise")

# prompt بيحوّل سؤال المتابعة لسؤال كامل (ده اللي بيخلّي الـ memory شغال مع البحث)
rewrite_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Given the chat history, rewrite the last question so it can be understood "
     "on its own, without the history. If it is already standalone, return it as is. "
     "Return only the question."),
    MessagesPlaceholder("chat_history"),
    ("human", "{question}"),
])

# prompt الإجابة: بيجبر الموديل يجاوب من السياق بس
rag_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are an assistant specialized in AI and programming. "
     "Answer the question using ONLY the provided context. Do not use outside knowledge. "
     "If the answer is in the context, set found=True. "
     "If it is not, set found=False and write exactly this in answer: "
     "The answer is not in the data. "
     "Keep the answer clear and concise."),
    MessagesPlaceholder("chat_history"),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])

# ==================== 4) تحميل كل حاجة مرة واحدة ====================
@st.cache_resource(show_spinner="Loading the knowledge base... (the first run takes a few minutes)")
def load_rag():
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )

    # نفتح القاعدة (أو نعملها لو مش موجودة)
    vectorstore = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)

    # لو فاضية، نملاها من الداتا مرة واحدة
    if vectorstore._collection.count() == 0:
        chunks = split_documents(load_documents())
        if not chunks:
            st.error("No data found: the 'data' folder has no usable .txt files.")
            st.stop()
        vectorstore.add_documents(chunks)

    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})   # أقرب 5 قطع

    primary_llm = ChatGroq(model=PRIMARY_MODEL, temperature=0)
    backup_llm = ChatGoogleGenerativeAI(model=BACKUP_MODEL)
    llm = primary_llm.with_fallbacks([backup_llm])                  # لو الأساسي فشل يشتغل الاحتياطي
    structured_llm = primary_llm.with_structured_output(RAGAnswer).with_fallbacks(
        [backup_llm.with_structured_output(RAGAnswer)]
    )
    return retriever, llm, structured_llm

# ----- فحص مؤقت (هنمسحه بعد ما نتأكد) -----
st.write("DEBUG folder:", DATA_DIR, os.path.isdir(DATA_DIR))
st.write("DEBUG files:", os.listdir(DATA_DIR) if os.path.isdir(DATA_DIR) else "no folder")
_docs = load_documents()
st.write("DEBUG docs:", len(_docs), "| chunks:", len(split_documents(_docs)))
# ------------------------------------------

retriever, llm, structured_llm = load_rag()

# ==================== 5) دالة السؤال والجواب ====================
def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)

def get_text(msg):
    """بتطلّع النص سواء الرد string (Groq) أو قايمة blocks (Gemini)"""
    if isinstance(msg.content, str):
        return msg.content
    return "".join(b.get("text", "") for b in msg.content if isinstance(b, dict))

def to_messages(messages):
    """بتحوّل رسائل الشات المحفوظة لرسائل LangChain (آخر 6 بس) = الـ memory"""
    out = []
    for m in messages[-6:]:
        if m["role"] == "user":
            out.append(HumanMessage(content=m["content"]))
        else:
            out.append(AIMessage(content=m["content"]))
    return out

def ask(question, history):
    # 1) لو فيه محادثة سابقة، نحوّل السؤال لسؤال كامل
    if history:
        standalone = get_text(llm.invoke(
            rewrite_prompt.invoke({"chat_history": history, "question": question})
        )).strip()
    else:
        standalone = question

    # 2) نجيب أقرب القطع من Chroma
    found_docs = retriever.invoke(standalone)

    # 3) نسأل الموديل ونستلم إجابة منظمة
    result = structured_llm.invoke(rag_prompt.invoke({
        "chat_history": history,
        "context": format_docs(found_docs),
        "question": standalone,
    }))

    # 4) المصادر من الـ metadata، من غير تكرار، وبس لو الإجابة موجودة
    sources, seen = [], set()
    if result.found:
        for d in found_docs:
            if d.metadata["url"] not in seen:
                seen.add(d.metadata["url"])
                sources.append({"title": d.metadata["title"], "url": d.metadata["url"]})

    return {"answer": result.answer, "sources": sources}

def show_sources(sources):
    if sources:
        with st.expander("Sources"):
            for s in sources:
                st.markdown(f"- [{s['title']}]({s['url']})")

# ==================== 6) واجهة Streamlit ====================
st.title("🌸 AI & Programming Assistant")
st.caption("Ask me about AI and programming. I answer only from my Wikipedia data.")

if st.sidebar.button("🧹 Clear chat"):
    st.session_state.messages = []
    st.rerun()

# الـ session_state بتحفظ المحادثة بين كل مرة Streamlit بيعيد فيها تشغيل الملف
if "messages" not in st.session_state:
    st.session_state.messages = []

# نعرض المحادثة اللي فاتت
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        show_sources(m.get("sources"))

# مربع كتابة السؤال
question = st.chat_input("Ask a question...")

if question:
    history = to_messages(st.session_state.messages)     # الـ memory قبل السؤال الجديد
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                result = ask(question, history)
            except Exception as e:
                result = {"answer": f"Sorry, something went wrong ({type(e).__name__}).",
                          "sources": []}
        st.markdown(result["answer"])
        show_sources(result["sources"])

    st.session_state.messages.append(
        {"role": "assistant", "content": result["answer"], "sources": result["sources"]}
    )
