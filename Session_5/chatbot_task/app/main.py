import streamlit as st
import asyncio
import logging
from dataclasses import dataclass, field
import pypdfium2 as pdfium

@dataclass
class ChatMessage:
    role: str
    content: str
    sources: list = field(default_factory=list)  # gefundene Chunks (nur bei Antworten des Chatbots)
from src.chatbot import CustomChatBot, PDF_DOC_PATH
import os

INDEX_DATA = os.environ.get("INDEX_DATA", "0")
PULL_EMBEDDING_MODEL = os.environ.get("PULL_EMBEDDING_MODEL", "0")

# Configure logger
logging.basicConfig(
    level=logging.INFO,  # Change to DEBUG for more details
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(),  # Console logs
    ],
)

logger = logging.getLogger(__name__)


@st.cache_data
def render_pdf_page(pdf_path: str, page_index: int):
    """Rendert eine einzelne PDF-Seite als Bild."""
    pdf = pdfium.PdfDocument(pdf_path)
    return pdf[page_index].render(scale=1.5).to_pil()


def show_sources(sources: list):
    """Zeigt unter einer Antwort, aus welchen Buchseiten sie stammt (Issue #6)."""
    if not sources:
        return
    pages = sorted({s["page_label"] for s in sources}, key=lambda p: int(p) if str(p).isdigit() else 0)
    st.caption(f"Quellen: {len(sources)} Textstellen auf Buchseite(n) {', '.join(str(p) for p in pages)}")
    for i, src in enumerate(sources):
        with st.expander(f"Quelle {i + 1}: Buchseite {src['page_label']} (PDF-Seite {src['page'] + 1})"):
            st.markdown(src["text"])
            try:
                st.image(render_pdf_page(PDF_DOC_PATH, src["page"]), caption=f"PDF-Seite {src['page'] + 1}")
            except Exception as e:
                logger.warning(f"PDF-Seite konnte nicht angezeigt werden: {e}")

# Initialize chatbot instance (avoid reloading)
if "bot" not in st.session_state:
    st.session_state["bot"] = CustomChatBot(index_data=bool(int(INDEX_DATA)), pull_embedding_model=bool(int(PULL_EMBEDDING_MODEL)))

# Streamlit UI setup
st.set_page_config(page_title="ChatDoc", page_icon="📄")
st.header("Chat with your Document")

# Initialize session state
if "messages" not in st.session_state:
    st.session_state["messages"] = [ChatMessage(role="assistant", content="How can I help you?")]

if len(st.session_state["messages"]) == 0 or st.sidebar.button("Clear message history"):
    st.session_state["messages"].clear()
    st.session_state["messages"] = [ChatMessage(role="assistant", content="How can I help you?")]

# Display chat messages (inkl. Quellen frueherer Antworten)
for msg in st.session_state.messages:
    with st.chat_message(msg.role):
        st.write(msg.content)
        show_sources(msg.sources)

# Handle user input
if user_query := st.chat_input(placeholder="Ask me anything!"):
    st.session_state.messages.append(ChatMessage(role="user", content=user_query))
    logger.info(f"Write user message in session state {user_query}")
    st.chat_message("user").write(user_query)

    async def handle_user_query(user_query):
        container = st.empty()
        answer = ""
        sources = []
        try:
            bot = st.session_state["bot"]
            # 0. Folgefrage mithilfe des Chatverlaufs eigenstaendig machen (Issue #8)
            #    Verlauf = alle Nachrichten ohne Begruessung und ohne die aktuelle Frage
            history = [{"role": m.role, "content": m.content} for m in st.session_state.messages[1:-1]]
            search_query = bot.make_standalone_question(user_query, history)
            if search_query != user_query:
                st.caption(f"Verstanden als: {search_query}")
            # 1. Passende Chunks EINMAL suchen und ihre Seitenzahlen merken
            docs = bot.retrieve(search_query)
            sources = [
                {
                    "text": d.page_content,
                    "page": int(d.metadata.get("page", 0)),
                    "page_label": d.metadata.get("page_label", int(d.metadata.get("page", 0)) + 1),
                }
                for d in docs
            ]
            # 2. Antwort mit genau diesen Chunks streamen
            async for chunk in bot.astream_with_docs(search_query, docs):
                answer += chunk
                container.markdown(answer)
        except Exception as e:
            logger.error(f"Error processing query: {e}")
            container.error("An error occurred while processing your request.")

        # Store assistant response in session state
        if answer:
            logger.info(f"Write assistant message in session state {user_query}")
            st.session_state.messages.append(ChatMessage(role="assistant", content=answer, sources=sources))
            show_sources(sources)

    with st.chat_message("assistant"):
        with st.spinner("Searching for information in your documents and generation response..."):
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            loop.run_until_complete(handle_user_query(user_query))