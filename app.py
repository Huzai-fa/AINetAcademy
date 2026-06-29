import streamlit as st
import os
import PyPDF2
from typing import List, Dict, Tuple, Optional, Iterator
import nltk
from nltk.tokenize import sent_tokenize
import re
from collections import Counter
import math
from openai import OpenAI
import json
from datetime import datetime
import time
import threading
import tempfile
import hashlib
from functools import lru_cache

# Page configuration
st.set_page_config(
    page_title="Networking Lecture Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better UI with streaming animation
st.markdown("""
    <style>
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        margin-bottom: 2rem;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 10px;
        margin-bottom: 0.5rem;
    }
    .user-message {
        background-color: #e3f2fd;
        border-left: 4px solid #1976d2;
    }
    .assistant-message {
        background-color: #f5f5f5;
        border-left: 4px solid #4caf50;
    }
    .stButton button {
        width: 100%;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        font-weight: bold;
        transition: all 0.3s;
    }
    .stButton button:hover {
        transform: scale(1.02);
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
    }
    .streaming-cursor {
        display: inline-block;
        width: 2px;
        height: 1em;
        background-color: #667eea;
        animation: blink 0.8s infinite;
        margin-left: 2px;
        vertical-align: text-bottom;
    }
    @keyframes blink {
        0%, 50% { opacity: 1; }
        51%, 100% { opacity: 0; }
    }
    .status-indicator {
        padding: 8px 12px;
        border-radius: 8px;
        margin: 4px 0;
        font-size: 0.9rem;
    }
    .status-ready {
        background-color: #d4edda;
        color: #155724;
        border-left: 4px solid #28a745;
    }
    .status-warning {
        background-color: #fff3cd;
        color: #856404;
        border-left: 4px solid #ffc107;
    }
    .status-error {
        background-color: #f8d7da;
        color: #721c24;
        border-left: 4px solid #dc3545;
    }
    .typing-indicator {
        display: inline-block;
        padding: 8px 16px;
        background: #f0f0f0;
        border-radius: 20px;
        color: #666;
        font-size: 0.9rem;
    }
    .typing-indicator span {
        display: inline-block;
        animation: pulse 1.4s infinite;
        animation-fill-mode: both;
    }
    .typing-indicator span:nth-child(2) {
        animation-delay: 0.2s;
    }
    .typing-indicator span:nth-child(3) {
        animation-delay: 0.4s;
    }
    @keyframes pulse {
        0%, 80%, 100% { opacity: 0; }
        40% { opacity: 1; }
    }
    </style>
""", unsafe_allow_html=True)

# Initialize session state
def init_session_state():
    if 'assistant' not in st.session_state:
        st.session_state.assistant = None
    if 'messages' not in st.session_state:
        st.session_state.messages = []
    if 'pdf_loaded' not in st.session_state:
        st.session_state.pdf_loaded = False
    if 'mode' not in st.session_state:
        st.session_state.mode = "hybrid"
    if 'api_key_set' not in st.session_state:
        st.session_state.api_key_set = False
    if 'response_cache' not in st.session_state:
        st.session_state.response_cache = {}
    if 'streaming' not in st.session_state:
        st.session_state.streaming = False

init_session_state()

class StreamingNetworkingAssistant:
    """
    AI Assistant with streaming support for real-time responses
    """
    
    def __init__(self, api_key: str, model: str = "openai/gpt-oss-120b", mode: str = "hybrid"):
        self.api_key = api_key
        self.model = model
        self.professor_name = "Siddarth"
        self.mode = mode
        self.client = OpenAI(
            base_url="https://integrate.api.nvidia.com/v1",
            api_key=api_key
        )
        self.chunks = []
        self.tfidf_vectorizer = None
        self.tfidf_matrix = None
        self.topic_summaries = {}
        self.chat_history = []
        self.lecture_notes = []
        self.slide_content = []
        
        # Download NLTK data if not present
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt')
    
    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """Extract text from PDF file with multiple fallback methods"""
        text = ""
        
        try:
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                
                if pdf_reader.is_encrypted:
                    try:
                        pdf_reader.decrypt('')
                    except:
                        common_passwords = ['password', '123456', 'admin', '', 'password123']
                        for pwd in common_passwords:
                            try:
                                pdf_reader.decrypt(pwd)
                                break
                            except:
                                continue
                
                for page in pdf_reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
                
                if text:
                    return text
        except Exception as e:
            pass
        
        # Try pdfplumber
        try:
            import pdfplumber
            with pdfplumber.open(pdf_path) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
            if text:
                return text
        except:
            pass
        
        raise ValueError("Could not extract text from PDF. Please check if the PDF is readable.")
    
    def preprocess_text(self, text: str) -> str:
        """Clean and preprocess text"""
        text = text.lower()
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'[^a-zA-Z0-9\s.,!?\-/]', '', text)
        return text.strip()
    
    def chunk_text(self, text: str, chunk_size: int = 1500) -> List[str]:
        """Split text into chunks"""
        sentences = sent_tokenize(text)
        chunks = []
        current_chunk = ""
        
        for sentence in sentences:
            if len(current_chunk) + len(sentence) <= chunk_size:
                current_chunk += sentence + " "
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = sentence + " "
        
        if current_chunk:
            chunks.append(current_chunk.strip())
        
        return chunks
    
    def load_pdf(self, pdf_path: str, chunk_size: int = 1500):
        """Load and process PDF file"""
        text = self.extract_text_from_pdf(pdf_path)
        
        if not text:
            raise ValueError("No text extracted from PDF")
        
        text = self.preprocess_text(text)
        self.chunks = self.chunk_text(text, chunk_size)
        
        # Use TF-IDF for faster similarity search
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.metrics.pairwise import cosine_similarity
            
            self.tfidf_vectorizer = TfidfVectorizer(
                max_features=1000,
                stop_words='english',
                ngram_range=(1, 2)
            )
            self.tfidf_matrix = self.tfidf_vectorizer.fit_transform(self.chunks)
        except:
            # Fallback to simple method if sklearn not available
            self._build_vocabulary(self.chunks)
    
    def _build_vocabulary(self, chunks: List[str]):
        """Fallback vocabulary building"""
        all_tokens = []
        for chunk in chunks:
            tokens = self._tokenize(chunk)
            all_tokens.extend(tokens)
        
        unique_words = list(set(all_tokens))
        self.vocabulary = {word: idx for idx, word in enumerate(unique_words)}
        
        self.chunk_vectors = []
        for chunk in chunks:
            tokens = self._tokenize(chunk)
            vector = self._create_vector(tokens)
            self.chunk_vectors.append(vector)
    
    def _tokenize(self, text: str) -> List[str]:
        """Tokenize text with stopwords"""
        tokens = text.split()
        stopwords = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 
                    'of', 'with', 'by', 'from', 'up', 'about', 'into', 'through', 'during',
                    'including', 'without', 'against', 'between', 'among', 'upon', 'etc',
                    'fig', 'figure', 'table', 'shown', 'shows', 'below', 'above'}
        return [token for token in tokens if token not in stopwords]
    
    def _create_vector(self, tokens: List[str]) -> List[float]:
        """Create vector from tokens"""
        tf = Counter(tokens)
        vector = [0.0] * len(self.vocabulary)
        for token, count in tf.items():
            if token in self.vocabulary:
                vector[self.vocabulary[token]] = count
        
        norm = math.sqrt(sum(v * v for v in vector))
        if norm > 0:
            vector = [v / norm for v in vector]
        
        return vector
    
    def find_relevant_chunks(self, query: str, top_k: int = 5) -> List[Tuple[str, float]]:
        """Find most relevant chunks"""
        if not self.chunks:
            return []
        
        # Use TF-IDF if available
        if hasattr(self, 'tfidf_vectorizer') and self.tfidf_vectorizer is not None:
            try:
                from sklearn.metrics.pairwise import cosine_similarity
                query_vector = self.tfidf_vectorizer.transform([query])
                similarities = cosine_similarity(query_vector, self.tfidf_matrix).flatten()
                top_indices = similarities.argsort()[-top_k:][::-1]
                return [(self.chunks[i], float(similarities[i])) for i in top_indices]
            except:
                pass
        
        # Fallback to manual method
        query = self.preprocess_text(query)
        query_tokens = self._tokenize(query)
        query_vector = self._create_vector(query_tokens)
        
        similarities = []
        for chunk_vector in self.chunk_vectors:
            sim = self._cosine_similarity(query_vector, chunk_vector)
            similarities.append(sim)
        
        top_indices = sorted(range(len(similarities)), 
                           key=lambda i: similarities[i], 
                           reverse=True)[:top_k]
        
        return [(self.chunks[i], similarities[i]) for i in top_indices]
    
    def _cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """Calculate cosine similarity"""
        dot_product = sum(a * b for a, b in zip(vec1, vec2))
        mag1 = math.sqrt(sum(a * a for a in vec1))
        mag2 = math.sqrt(sum(b * b for b in vec2))
        
        if mag1 == 0 or mag2 == 0:
            return 0.0
        
        return dot_product / (mag1 * mag2)
    
    def stream_response(self, prompt: str, system_prompt: str = None, 
                       temperature: float = 0.7) -> Iterator[str]:
        """Stream response from NVIDIA API"""
        if system_prompt is None:
            system_prompt = f"""You are Professor {self.professor_name}, a knowledgeable networking professor.
            Provide clear, well-structured responses. Be friendly and educational.
            Keep responses focused and avoid unnecessary verbosity."""
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt}
        ]
        
        try:
            # Create streaming completion
            stream = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                top_p=0.95,
                max_tokens=2048,
                stream=True
            )
            
            for chunk in stream:
                if chunk.choices[0].delta.content is not None:
                    yield chunk.choices[0].delta.content
                    
        except Exception as e:
            yield f"Error: {str(e)}"
    
    def chatbot_response_stream(self, user_message: str) -> Iterator[str]:
        """Stream chatbot response"""
        self.chat_history.append({
            'role': 'user',
            'content': user_message,
            'timestamp': datetime.now().isoformat()
        })
        
        # Get relevant chunks
        relevant_chunks = self.find_relevant_chunks(user_message, top_k=3)
        chunk_context = "\n\n".join([chunk for chunk, _ in relevant_chunks[:3]]) if relevant_chunks else ""
        
        # Get recent history
        recent_history = "\n".join([
            f"{msg['role']}: {msg['content']}" 
            for msg in self.chat_history[-5:]
        ])
        
        prompt = f"""
        You are Professor {self.professor_name}, a helpful networking educator.
        
        Previous conversation:
        {recent_history}
        
        PDF content:
        {chunk_context[:1500]}
        
        Student's question: {user_message}
        
        Provide a clear, concise response.
        """
        
        system_prompt = f"""You are Professor {self.professor_name}, a knowledgeable networking professor.
        Provide clear, well-structured responses. Be friendly and educational.
        Keep responses focused and avoid unnecessary verbosity."""
        
        return self.stream_response(prompt, system_prompt, temperature=0.7)
    
    def prepare_lecture_stream(self, topic: str) -> Iterator[str]:
        """Stream lecture preparation"""
        relevant_chunks = self.find_relevant_chunks(topic, top_k=5)
        
        if not relevant_chunks:
            yield "No relevant content found for this topic."
            return
        
        context = "\n\n".join([chunk for chunk, _ in relevant_chunks[:3]])
        
        prompt = f"""
        As Professor {self.professor_name}, prepare a lecture on: {topic}
        
        Based on this content:
        {context[:1500]}
        
        Create:
        1. Lecture Title and Learning Objectives
        2. Key Concepts (5-7 bullet points)
        3. Practical Examples
        4. Summary and Key Takeaways
        
        Make it clear and educational.
        """
        
        system_prompt = f"""You are Professor {self.professor_name}, an expert networking educator.
        Provide clear, structured, and educational content. Be concise and focused."""
        
        yield from self.stream_response(prompt, system_prompt, temperature=0.3)
    
    def generate_slides_stream(self, topic: str, num_slides: int = 10) -> Iterator[str]:
        """Stream slide generation"""
        relevant_chunks = self.find_relevant_chunks(topic, top_k=5)
        context = "\n\n".join([chunk for chunk, _ in relevant_chunks[:3]])
        
        prompt = f"""
        As Professor {self.professor_name}, create {num_slides} slides on: {topic}
        
        Based on this content:
        {context[:1500]}
        
        For each slide, provide:
        1. Title
        2. Key Points (3-4 bullet points)
        
        Format: Slide 1: Title\n- Point 1\n- Point 2\n...
        """
        
        system_prompt = f"""You are Professor {self.professor_name}, creating presentation slides.
        Be clear and concise. Format slides properly with numbering."""
        
        yield from self.stream_response(prompt, system_prompt, temperature=0.3)
    
    def create_student_handout_stream(self, topic: str) -> Iterator[str]:
        """Stream handout creation"""
        relevant_chunks = self.find_relevant_chunks(topic, top_k=4)
        context = "\n\n".join([chunk for chunk, _ in relevant_chunks[:2]])
        
        prompt = f"""
        As Professor {self.professor_name}, create a handout for: {topic}
        
        Based on this content:
        {context[:1000]}
        
        Include:
        1. Key Concepts (5-7 bullet points)
        2. Important Terminology with definitions
        3. 3-5 Study Questions
        
        Make it student-friendly and concise.
        """
        
        system_prompt = f"""You are Professor {self.professor_name}, creating student handouts.
        Make content clear, concise, and student-friendly."""
        
        yield from self.stream_response(prompt, system_prompt, temperature=0.3)

# Sidebar
with st.sidebar:
    st.title("🎓 Networking Assistant")
    st.markdown("---")
    
    # API Key Section
    with st.expander("🔑 API Configuration", expanded=not st.session_state.api_key_set):
        api_key = st.text_input("NVIDIA API Key", type="password", 
                               placeholder="Enter your API key")
        if st.button("Set API Key", use_container_width=True):
            if api_key:
                st.session_state.api_key = api_key
                st.session_state.api_key_set = True
                st.success("✅ API Key set!")
                st.rerun()
            else:
                st.error("Please enter a valid API key")
    
    # PDF Upload Section
    with st.expander("📄 Upload PDF", expanded=True):
        uploaded_file = st.file_uploader("Choose a PDF file", type="pdf")
        if uploaded_file is not None and st.session_state.api_key_set:
            if st.button("Load PDF", type="primary", use_container_width=True):
                try:
                    with st.spinner("Loading PDF..."):
                        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                            tmp_file.write(uploaded_file.getvalue())
                            tmp_path = tmp_file.name
                        
                        st.session_state.assistant = StreamingNetworkingAssistant(
                            api_key=st.session_state.api_key,
                            mode=st.session_state.mode
                        )
                        
                        st.session_state.assistant.load_pdf(tmp_path)
                        st.session_state.pdf_loaded = True
                        
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": f"✅ PDF '{uploaded_file.name}' loaded! I'm ready to help with networking topics.\n\n💡 Try asking about:\n- Network protocols\n- OSI model\n- TCP/IP\n- Network security"
                        })
                        
                        os.unlink(tmp_path)
                        st.success("PDF loaded successfully!")
                        st.rerun()
                except Exception as e:
                    st.error(f"")
    
    # Status
    st.markdown("---")
    st.markdown("### 📊 Status")
    
    if st.session_state.api_key_set:
        st.markdown('<div class="status-indicator status-ready">🔑 API: Configured</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="status-indicator status-error">🔑 API: Not configured</div>', unsafe_allow_html=True)
    
    if st.session_state.pdf_loaded:
        st.markdown('<div class="status-indicator status-ready">📄 PDF: Loaded</div>', unsafe_allow_html=True)
        if st.session_state.assistant and st.session_state.assistant.chunks:
            st.markdown(f"📚 Chunks: {len(st.session_state.assistant.chunks)}")
    else:
        st.markdown('<div class="status-indicator status-warning">📄 PDF: Not loaded</div>', unsafe_allow_html=True)

# Main content
st.markdown("""
    <div class="main-header">
        <h1>🎓 Networking Lecture Assistant</h1>
        <p>AI Assistant for Professor Siddarth - Fast Lecture Preparation & Student Chatbot</p>
        <p style="font-size: 0.9rem; opacity: 0.9;">⚡ Real-time streaming responses</p>
    </div>
""", unsafe_allow_html=True)

# Create tabs
tab1, tab2, tab3 = st.tabs(["💬 Chat", "📚 Lecture Tools", "⚡ Quick Questions"])

with tab1:
    # Chat container
    chat_container = st.container()
    with chat_container:
        if not st.session_state.messages:
            st.info("👋 Welcome! Upload a PDF and start chatting about networking topics.")
        else:
            for message in st.session_state.messages:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])
    
    # Chat input
    if st.session_state.pdf_loaded and st.session_state.api_key_set:
        if prompt := st.chat_input("Ask about networking topics..."):
            # Add user message
            st.session_state.messages.append({"role": "user", "content": prompt})
            
            with st.chat_message("user"):
                st.markdown(prompt)
            
            # Get streaming response
            with st.chat_message("assistant"):
                # Create a placeholder for streaming text
                message_placeholder = st.empty()
                full_response = ""
                
                # Show typing indicator
                with st.spinner("Thinking..."):
                    if st.session_state.assistant:
                        try:
                            # Determine which function to call
                            if prompt.startswith("prepare lecture "):
                                topic = prompt.replace("prepare lecture ", "").strip()
                                stream = st.session_state.assistant.prepare_lecture_stream(topic)
                            elif prompt.startswith("create slides "):
                                parts = prompt.replace("create slides ", "").strip().split()
                                if len(parts) >= 1:
                                    topic = parts[0]
                                    num_slides = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 10
                                    stream = st.session_state.assistant.generate_slides_stream(topic, num_slides)
                                else:
                                    stream = st.session_state.assistant.chatbot_response_stream(prompt)
                            elif prompt.startswith("handout "):
                                topic = prompt.replace("handout ", "").strip()
                                stream = st.session_state.assistant.create_student_handout_stream(topic)
                            else:
                                stream = st.session_state.assistant.chatbot_response_stream(prompt)
                            
                            # Stream the response
                            for chunk in stream:
                                if chunk:
                                    full_response += chunk
                                    # Update the placeholder with the accumulated text
                                    message_placeholder.markdown(full_response + '<span class="streaming-cursor"></span>', 
                                                                unsafe_allow_html=True)
                                    time.sleep(0.01)  # Small delay for smooth streaming
                            
                            # Remove cursor when done
                            message_placeholder.markdown(full_response)
                            
                            # Save full response to chat history
                            st.session_state.messages.append({"role": "assistant", "content": full_response})
                            
                        except Exception as e:
                            st.error(f"Error: {str(e)}")

with tab2:
    st.markdown("### 📚 Lecture Preparation Tools")
    
    if not st.session_state.pdf_loaded:
        st.warning("⚠️ Please upload a PDF first to use these tools.")
    else:
        col1, col2 = st.columns(2)
        
        with col1:
            topic = st.text_input("Topic:", placeholder="e.g., TCP/IP, OSI Model, Network Security")
            
            if st.button("📖 Prepare Lecture", use_container_width=True):
                if topic and st.session_state.assistant:
                    # Add user message
                    st.session_state.messages.append({"role": "user", "content": f"prepare lecture {topic}"})
                    
                    with st.chat_message("user"):
                        st.markdown(f"**prepare lecture {topic}**")
                    
                    with st.chat_message("assistant"):
                        message_placeholder = st.empty()
                        full_response = ""
                        
                        with st.spinner("Preparing lecture..."):
                            try:
                                stream = st.session_state.assistant.prepare_lecture_stream(topic)
                                
                                for chunk in stream:
                                    if chunk:
                                        full_response += chunk
                                        message_placeholder.markdown(full_response + '<span class="streaming-cursor"></span>', 
                                                                    unsafe_allow_html=True)
                                        time.sleep(0.01)
                                
                                message_placeholder.markdown(full_response)
                                st.session_state.messages.append({"role": "assistant", "content": full_response})
                            except Exception as e:
                                st.error(f"Error: {str(e)}")
            
            if st.button("📝 Create Handout", use_container_width=True):
                if topic and st.session_state.assistant:
                    st.session_state.messages.append({"role": "user", "content": f"handout {topic}"})
                    
                    with st.chat_message("user"):
                        st.markdown(f"**handout {topic}**")
                    
                    with st.chat_message("assistant"):
                        message_placeholder = st.empty()
                        full_response = ""
                        
                        with st.spinner("Creating handout..."):
                            try:
                                stream = st.session_state.assistant.create_student_handout_stream(topic)
                                
                                for chunk in stream:
                                    if chunk:
                                        full_response += chunk
                                        message_placeholder.markdown(full_response + '<span class="streaming-cursor"></span>', 
                                                                    unsafe_allow_html=True)
                                        time.sleep(0.01)
                                
                                message_placeholder.markdown(full_response)
                                st.session_state.messages.append({"role": "assistant", "content": full_response})
                            except Exception as e:
                                st.error(f"Error: {str(e)}")
        
        with col2:
            num_slides = st.number_input("Number of slides:", min_value=5, max_value=30, value=10)
            
            if st.button("📊 Generate Slides", use_container_width=True):
                if topic and st.session_state.assistant:
                    st.session_state.messages.append({"role": "user", "content": f"create slides {topic} {num_slides}"})
                    
                    with st.chat_message("user"):
                        st.markdown(f"**create slides {topic} {num_slides}**")
                    
                    with st.chat_message("assistant"):
                        message_placeholder = st.empty()
                        full_response = ""
                        
                        with st.spinner("Generating slides..."):
                            try:
                                stream = st.session_state.assistant.generate_slides_stream(topic, num_slides)
                                
                                for chunk in stream:
                                    if chunk:
                                        full_response += chunk
                                        message_placeholder.markdown(full_response + '<span class="streaming-cursor"></span>', 
                                                                    unsafe_allow_html=True)
                                        time.sleep(0.01)
                                
                                message_placeholder.markdown(full_response)
                                st.session_state.messages.append({"role": "assistant", "content": full_response})
                            except Exception as e:
                                st.error(f"Error: {str(e)}")

with tab3:
    st.markdown("### ⚡ Quick Questions")
    st.markdown("Click any question to get an instant response:")
    
    if not st.session_state.pdf_loaded:
        st.warning("⚠️ Please upload a PDF first.")
    else:
        quick_questions = [
            "What is the OSI model and its 7 layers?",
            "Explain TCP/IP protocol suite",
            "What is network security and why is it important?",
            "Explain routing protocols (RIP, OSPF, BGP)",
            "What is cloud networking?",
            "Explain IP addressing and subnetting",
            "What are network topologies?",
            "Explain DNS and how it works"
        ]
        
        # Create grid of questions
        cols = st.columns(2)
        for i, q in enumerate(quick_questions):
            with cols[i % 2]:
                if st.button(q, key=f"quick_{i}", use_container_width=True):
                    st.session_state.messages.append({"role": "user", "content": q})
                    
                    with st.chat_message("user"):
                        st.markdown(q)
                    
                    with st.chat_message("assistant"):
                        message_placeholder = st.empty()
                        full_response = ""
                        
                        with st.spinner("Thinking..."):
                            try:
                                stream = st.session_state.assistant.chatbot_response_stream(q)
                                
                                for chunk in stream:
                                    if chunk:
                                        full_response += chunk
                                        message_placeholder.markdown(full_response + '<span class="streaming-cursor"></span>', 
                                                                    unsafe_allow_html=True)
                                        time.sleep(0.01)
                                
                                message_placeholder.markdown(full_response)
                                st.session_state.messages.append({"role": "assistant", "content": full_response})
                            except Exception as e:
                                st.error(f"Error: {str(e)}")

# Footer
st.markdown("---")
st.markdown("""
    <div style="text-align: center; color: #666; padding: 1rem;">
        <p>🎓 Networking Lecture Assistant | Built with Streamlit & NVIDIA AI</p>
        <p style="font-size: 0.8rem;">⚡ Real-time streaming responses | Professor Siddarth's AI Teaching Assistant</p>
    </div>
""", unsafe_allow_html=True)