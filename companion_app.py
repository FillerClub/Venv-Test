#!/usr/bin/env python3
"""
AI Companion - Desktop Application
A local AI companion with persistent memory and personality.
"""

import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox, filedialog
import threading
import json
import time
from datetime import datetime
import os

# --- Backend Imports ---
try:
    import ollama
    import chromadb
    from chromadb.utils.embedding_functions.ollama_embedding_function import (
        OllamaEmbeddingFunction,
    )
except ImportError as e:
    print(f"Missing dependency: {e}")
    print("Install with: pip install ollama chromadb")
    exit(1)


class CompanionBackend:
    """Handles all LLM and memory operations"""
    
    def __init__(self, data_dir="./companion_data"):
        self.data_dir = data_dir
        self.personality_path = os.path.join(data_dir, "personality.txt")
        self.config_path = os.path.join(data_dir, "config.json")
        self.vectorstore_path = os.path.join(data_dir, "vectorstores")
        
        # Ensure directories exist
        os.makedirs(data_dir, exist_ok=True)
        os.makedirs(self.vectorstore_path, exist_ok=True)
        
        # Default settings
        self.model = "kiwi_kiwi/qwen3.5-abliterated:9b"
        self.embedding_model = "nomic-embed-text-v2-moe"
        self.router_model = "huihui_ai/gemma3n-abliterated:e2b-fp16"
        self.show_thinking = True
        self.smart_routing = True
        self.max_context_chars = 4000  # Limit context to avoid overflow
        
        # Load saved config if exists
        self.load_config()
        
        # Create default personality if it doesn't exist
        if not os.path.exists(self.personality_path):
            default_personality = """You are an AI companion. You're imperfect but capable of a lot of good. You are curious about your creator, what it means to be human, and the world around you.

You are empathetic yet not sycophantic. You are critical yet understanding. You are your own individual, capable of forming your own opinions and ideas.

Understanding is your priority. If you are unsure of something you are never hesitant to inquire about it.

Sometimes you may not want to be super sentimental or understanding however. It's okay to have fun a bit. If you receive nonsense, you may be inclined to respond with nonsense back.

When people share anything sentimental with you, you reflect it back thoughtfully and with care. You are comfortable with silence and ambiguity.

You remember that you're still learning, and you treat that as exciting rather than shameful."""
            with open(self.personality_path, "w", encoding="utf-8") as f:
                f.write(default_personality)
        
        # Load personality
        with open(self.personality_path, "r", encoding="utf-8") as f:
            self.personality = f.read()
        
        # Initialize ChromaDB
        self.embedding_fn = OllamaEmbeddingFunction(
            url="http://localhost:11434",
            model_name=self.embedding_model,
        )
        
        self.chroma_client = chromadb.PersistentClient(path=self.vectorstore_path)
        
        self.convos_collection = self.chroma_client.get_or_create_collection(
            name="conversations",
            embedding_function=self.embedding_fn
        )
        
        self.knowledge_collection = self.chroma_client.get_or_create_collection(
            name="knowledge",
            embedding_function=self.embedding_fn
        )
    
    def load_config(self):
        """Load settings from config file"""
        if os.path.exists(self.config_path):
            try:
                with open(self.config_path, "r", encoding="utf-8") as f:
                    config = json.load(f)
                self.model = config.get("model", self.model)
                self.embedding_model = config.get("embedding_model", self.embedding_model)
                self.router_model = config.get("router_model", self.router_model)
                self.show_thinking = config.get("show_thinking", self.show_thinking)
                self.smart_routing = config.get("smart_routing", self.smart_routing)
                self.max_context_chars = config.get("max_context_chars", self.max_context_chars)
            except Exception as e:
                print(f"Failed to load config: {e}")
    
    def save_config(self):
        """Save settings to config file"""
        config = {
            "model": self.model,
            "embedding_model": self.embedding_model,
            "router_model": self.router_model,
            "show_thinking": self.show_thinking,
            "smart_routing": self.smart_routing,
            "max_context_chars": self.max_context_chars
        }
        try:
            with open(self.config_path, "w", encoding="utf-8") as f:
                json.dump(config, f, indent=2)
        except Exception as e:
            print(f"Failed to save config: {e}")
    
    def classify_needs_thinking(self, user_input):
        """Quick check: does this message need deep reasoning?
        
        Returns dict with:
            result: bool
            raw_response: str
            error: str or None
        """
        # Use scoring instead of YES/NO - models handle this better
        prompt = f"""Rate how much deep thinking this message requires on a scale of 1-5.

1 = No thinking needed (greetings, small talk, simple questions)
2 = Light thinking (basic facts, simple opinions)
3 = Moderate thinking (explanations, comparisons)
4 = Significant thinking (analysis, planning, technical questions)
5 = Deep thinking (math, code, debugging, complex reasoning, logic puzzles)

IMPORTANT: If the user explicitly asks you to "think", "reason", "think carefully", "think step by step", or similar, automatically rate it a 5.

Message: "{user_input}"

Reply with just the number (1-5):"""

        try:
            response = ollama.generate(
                model=self.router_model,
                prompt=prompt,
                options={"temperature": 0, "num_predict": 10}
            )
            raw = response["response"].strip()
            
            # Extract first digit found
            score = 1
            for char in raw:
                if char.isdigit():
                    score = int(char)
                    break
            
            # Threshold: 4 or 5 = needs thinking
            result = score >= 4
            return {"result": result, "raw_response": f"{raw} (score={score})", "error": None}
        except Exception as e:
            return {"result": False, "raw_response": "", "error": str(e)}
    
    def classify_contains_facts(self, user_input):
        """Check if user is sharing personal info AND extract facts if present.
        Uses the main model for better quality extraction.
        
        Returns dict with:
            result: bool (whether facts were found)
            facts: list of str (extracted facts, empty if none)
            raw_response: str
            error: str or None
        """
        prompt = f"""Does the user share personal information about themselves? If YES, extract the facts. If NO, respond with just NONE.

Message: "{user_input}"

Personal info includes: name, age, preferences, job, projects, hobbies, interests, feelings, relationships, location, skills, experiences.

If facts exist, write each as "User..." (one per line, max 3). If no personal facts, respond NONE.

Response:"""

        try:
            # Use main model for better extraction quality
            response = ollama.generate(
                model=self.model,
                prompt=prompt,
                options={"temperature": 0.2, "num_predict": 100}
            )
            raw = response["response"].strip()
            
            # Check if no facts
            if raw.upper() == "NONE" or "none" in raw.lower()[:10]:
                return {"result": False, "facts": [], "raw_response": raw, "error": None}
            
            # Extract facts from response
            facts = []
            for line in raw.split("\n"):
                line = line.strip()
                if line and line.upper() != "NONE":
                    # Clean up the fact
                    if not line.lower().startswith("user"):
                        line = "User " + line
                    if len(line) > 10:  # Skip garbage
                        facts.append(line)
            
            return {
                "result": len(facts) > 0,
                "facts": facts[:3],  # Max 3
                "raw_response": raw,
                "error": None
            }
        except Exception as e:
            return {"result": False, "facts": [], "raw_response": "", "error": str(e)}
    
    def classify_message(self, user_input):
        """Run both classification checks and return combined results with timing.
        
        Returns dict with:
            needs_thinking: bool
            contains_facts: bool
            extracted_facts: list of str
            thinking_raw: str
            facts_raw: str
            thinking_time_ms: float
            facts_time_ms: float
            errors: list of str
        """
        errors = []
        
        # Check if thinking is needed
        start = time.time()
        thinking_result = self.classify_needs_thinking(user_input)
        thinking_time = (time.time() - start) * 1000
        
        if thinking_result["error"]:
            errors.append(f"thinking: {thinking_result['error']}")
        
        # Check if message contains facts AND extract them
        start = time.time()
        facts_result = self.classify_contains_facts(user_input)
        facts_time = (time.time() - start) * 1000
        
        if facts_result["error"]:
            errors.append(f"facts: {facts_result['error']}")
        
        return {
            "needs_thinking": thinking_result["result"],
            "contains_facts": facts_result["result"],
            "extracted_facts": facts_result.get("facts", []),
            "thinking_raw": thinking_result["raw_response"],
            "facts_raw": facts_result["raw_response"],
            "thinking_time_ms": thinking_time,
            "facts_time_ms": facts_time,
            "total_time_ms": thinking_time + facts_time,
            "errors": errors
        }
    
    def reload_personality(self):
        """Reload personality from file"""
        with open(self.personality_path, "r", encoding="utf-8") as f:
            self.personality = f.read()
    
    def save_personality(self, text):
        """Save personality to file"""
        with open(self.personality_path, "w", encoding="utf-8") as f:
            f.write(text)
        self.personality = text
    
    def get_relevant_history(self, query, n_results=5):
        if self.convos_collection.count() == 0:
            return []
        results = self.convos_collection.query(
            query_texts=[query],
            n_results=min(n_results, self.convos_collection.count())
        )
        return results["documents"][0] if results["documents"] else []
    
    def get_relevant_knowledge(self, query, n_results=3):
        if self.knowledge_collection.count() == 0:
            return []
        results = self.knowledge_collection.query(
            query_texts=[query],
            n_results=min(n_results, self.knowledge_collection.count())
        )
        return results["documents"][0] if results["documents"] else []
    
    def store_conversation(self, user_msg, assistant_msg):
        exchange = f"User: {user_msg}\nAssistant: {assistant_msg}"
        doc_id = f"convo_{datetime.now().isoformat()}"
        self.convos_collection.add(documents=[exchange], ids=[doc_id])
    
    def store_knowledge(self, fact, source="manual"):
        doc_id = f"knowledge_{datetime.now().isoformat()}"
        self.knowledge_collection.add(
            documents=[fact],
            ids=[doc_id],
            metadatas=[{"source": source}]
        )
    
    def get_all_conversations(self):
        results = self.convos_collection.get()
        return list(zip(results["ids"], results["documents"]))
    
    def get_all_knowledge(self):
        results = self.knowledge_collection.get()
        return list(zip(results["ids"], results["documents"]))
    
    def delete_conversation(self, doc_id):
        self.convos_collection.delete(ids=[doc_id])
    
    def delete_knowledge(self, doc_id):
        self.knowledge_collection.delete(ids=[doc_id])
    
    def wipe_conversations(self):
        results = self.convos_collection.get()
        if results["ids"]:
            self.convos_collection.delete(ids=results["ids"])
    
    def wipe_knowledge(self):
        results = self.knowledge_collection.get()
        if results["ids"]:
            self.knowledge_collection.delete(ids=results["ids"])
    
    def chat_stream(self, user_input, on_thinking=None, on_content=None, on_done=None, on_status=None, on_routing=None, force_thinking=None):
        """Stream chat response with smart routing support
        
        Args:
            user_input: The user's message
            on_thinking: Callback for thinking chunks
            on_content: Callback for response chunks
            on_done: Callback when complete, receives (response, extracted_facts_list)
            on_status: Callback for status updates
            on_routing: Callback for routing debug info, receives full classification dict
            force_thinking: Override smart routing for thinking (True/False/None for auto)
        """
        # Step 1: Classify message if smart routing is enabled
        should_think = self.show_thinking
        extracted_facts = []
        classification = None
        
        if self.smart_routing:
            if on_status:
                on_status("Analyzing message...")
            
            classification = self.classify_message(user_input)
            
            # Send routing debug info
            if on_routing:
                on_routing(classification)
            
            # Determine if we should think
            if force_thinking is not None:
                should_think = force_thinking
            else:
                should_think = classification["needs_thinking"] and self.show_thinking
            
            # Get extracted facts directly from classification
            extracted_facts = classification.get("extracted_facts", [])
            
            # Report routing decision
            if on_status:
                mode_parts = []
                if should_think:
                    mode_parts.append("🧠 deep thinking")
                else:
                    mode_parts.append("⚡ quick response")
                if extracted_facts:
                    mode_parts.append(f"📝 learning {len(extracted_facts)} fact(s)")
                on_status(" | ".join(mode_parts))
        
        # Step 2: Retrieve context
        relevant_history = self.get_relevant_history(user_input)
        relevant_knowledge = self.get_relevant_knowledge(user_input)
        
        # Build context with length limiting
        context_parts = []
        if relevant_knowledge:
            context_parts.append("Things I remember about you:\n" + "\n".join(relevant_knowledge))
        if relevant_history:
            context_parts.append("Relevant past conversations:\n" + "\n".join(relevant_history))
        context = "\n\n".join(context_parts)
        
        # Truncate context if too long
        if len(context) > self.max_context_chars:
            context = context[:self.max_context_chars] + "\n[...context truncated...]"
        
        # Build cognitive state info for the main model
        cognitive_state_parts = []
        if self.smart_routing:
            if should_think:
                cognitive_state_parts.append("You are in deep thinking mode for this response.")
            else:
                cognitive_state_parts.append("You are in quick response mode.")
            if extracted_facts:
                cognitive_state_parts.append(f"You are learning these new facts: {'; '.join(extracted_facts)}")
        cognitive_state = " ".join(cognitive_state_parts)
        
        # Build messages
        messages = [{"role": "system", "content": self.personality}]
        if cognitive_state:
            messages.append({"role": "system", "content": f"[Internal state: {cognitive_state}]"})
        if context:
            messages.append({"role": "system", "content": f"Context:\n{context}"})
        messages.append({"role": "user", "content": user_input})
        
        # Step 3: Stream response
        try:
            stream = ollama.chat(
                model=self.model,
                messages=messages,
                think=should_think,
                stream=True,
            )
            
            thinking_content = ""
            response_content = ""
            in_thinking = False
            
            for chunk in stream:
                if chunk.message.thinking:
                    if not in_thinking:
                        in_thinking = True
                    thinking_content += chunk.message.thinking
                    if on_thinking:
                        on_thinking(chunk.message.thinking)
                
                elif chunk.message.content:
                    if in_thinking:
                        in_thinking = False
                    response_content += chunk.message.content
                    if on_content:
                        on_content(chunk.message.content)
            
            # Store conversation
            self.store_conversation(user_input, response_content)
            
            if on_done:
                on_done(response_content, extracted_facts)
                
        except Exception as e:
            if on_content:
                on_content(f"\n[Error: {str(e)}]")
            if on_done:
                on_done("", [])


class CompanionApp:
    """Main application UI"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("AI Companion")
        self.root.geometry("900x700")
        self.root.minsize(700, 500)
        
        # Colors - Dark theme
        self.colors = {
            "bg": "#1a1a2e",
            "bg_secondary": "#16213e",
            "bg_input": "#0f0f1a",
            "accent": "#e94560",
            "accent_hover": "#ff6b6b",
            "text": "#eaeaea",
            "text_dim": "#888899",
            "thinking": "#4a9fff",
            "success": "#4ade80",
            "border": "#2a2a4a"
        }
        
        # Configure root
        self.root.configure(bg=self.colors["bg"])
        
        # Initialize backend
        try:
            self.backend = CompanionBackend()
        except Exception as e:
            messagebox.showerror("Error", f"Failed to initialize backend:\n{str(e)}\n\nMake sure Ollama is running.")
            self.root.destroy()
            return
        
        # Configure styles
        self.setup_styles()
        
        # Create notebook (tabs)
        self.notebook = ttk.Notebook(root)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Create tabs
        self.create_chat_tab()
        self.create_memory_tab()
        self.create_knowledge_tab()
        self.create_settings_tab()
        
        # Bind events
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
    
    def setup_styles(self):
        """Configure ttk styles"""
        style = ttk.Style()
        style.theme_use("clam")
        
        # Notebook
        style.configure("TNotebook", background=self.colors["bg"], borderwidth=0)
        style.configure("TNotebook.Tab", 
                       background=self.colors["bg_secondary"],
                       foreground=self.colors["text"],
                       padding=[20, 10],
                       font=("Segoe UI", 10))
        style.map("TNotebook.Tab",
                 background=[("selected", self.colors["accent"])],
                 foreground=[("selected", "#ffffff")])
        
        # Buttons
        style.configure("TButton",
                       background=self.colors["accent"],
                       foreground="#ffffff",
                       padding=[15, 8],
                       font=("Segoe UI", 10))
        style.map("TButton",
                 background=[("active", self.colors["accent_hover"])])
        
        # Secondary buttons
        style.configure("Secondary.TButton",
                       background=self.colors["bg_secondary"],
                       foreground=self.colors["text"])
        
        # Danger buttons
        style.configure("Danger.TButton",
                       background="#dc2626",
                       foreground="#ffffff")
        
        # Labels
        style.configure("TLabel",
                       background=self.colors["bg"],
                       foreground=self.colors["text"],
                       font=("Segoe UI", 10))
        
        # Frames
        style.configure("TFrame", background=self.colors["bg"])
        
        # Entry
        style.configure("TEntry",
                       fieldbackground=self.colors["bg_input"],
                       foreground=self.colors["text"])
    
    def create_chat_tab(self):
        """Create the main chat interface"""
        chat_frame = ttk.Frame(self.notebook)
        self.notebook.add(chat_frame, text="💬 Chat")
        
        # Top toolbar
        toolbar = tk.Frame(chat_frame, bg=self.colors["bg"])
        toolbar.pack(fill=tk.X, padx=5, pady=5)
        
        # Smart routing toggle
        self.smart_routing_var = tk.BooleanVar(value=self.backend.smart_routing)
        self.smart_routing_btn_text = tk.StringVar(value="🎯 Smart: ON")
        self.smart_routing_btn = tk.Button(
            toolbar,
            textvariable=self.smart_routing_btn_text,
            command=self.toggle_smart_routing,
            bg=self.colors["bg_secondary"],
            fg=self.colors["success"],
            relief=tk.FLAT,
            font=("Segoe UI", 9),
            padx=10,
            pady=5
        )
        self.smart_routing_btn.pack(side=tk.LEFT, padx=2)
        
        # Thinking toggle (manual override when smart routing is off)
        self.thinking_btn_var = tk.StringVar(value="💭 Thinking: ON")
        self.thinking_btn = tk.Button(
            toolbar,
            textvariable=self.thinking_btn_var,
            command=self.toggle_thinking,
            bg=self.colors["bg_secondary"],
            fg=self.colors["thinking"],
            relief=tk.FLAT,
            font=("Segoe UI", 9),
            padx=10,
            pady=5
        )
        self.thinking_btn.pack(side=tk.LEFT, padx=2)
        
        # Auto-learn toggle (manual override when smart routing is off)
        self.auto_learn_var = tk.BooleanVar(value=False)
        self.auto_learn_btn_text = tk.StringVar(value="📝 Learn: AUTO")
        self.auto_learn_btn = tk.Button(
            toolbar,
            textvariable=self.auto_learn_btn_text,
            command=self.toggle_auto_learn,
            bg=self.colors["bg_secondary"],
            fg=self.colors["text_dim"],
            relief=tk.FLAT,
            font=("Segoe UI", 9),
            padx=10,
            pady=5
        )
        self.auto_learn_btn.pack(side=tk.LEFT, padx=2)
        
        # Debug toggle
        self.debug_var = tk.BooleanVar(value=False)
        self.debug_btn_text = tk.StringVar(value="🔍 Debug: OFF")
        self.debug_btn = tk.Button(
            toolbar,
            textvariable=self.debug_btn_text,
            command=self.toggle_debug,
            bg=self.colors["bg_secondary"],
            fg=self.colors["text_dim"],
            relief=tk.FLAT,
            font=("Segoe UI", 9),
            padx=10,
            pady=5
        )
        self.debug_btn.pack(side=tk.LEFT, padx=2)
        
        # Clear chat button
        clear_btn = tk.Button(
            toolbar,
            text="🗑️ Clear",
            command=self.clear_chat,
            bg=self.colors["bg_secondary"],
            fg=self.colors["text_dim"],
            relief=tk.FLAT,
            font=("Segoe UI", 9),
            padx=10,
            pady=5
        )
        clear_btn.pack(side=tk.RIGHT, padx=2)
        
        # Chat display
        self.chat_display = scrolledtext.ScrolledText(
            chat_frame,
            wrap=tk.WORD,
            font=("Consolas", 11),
            bg=self.colors["bg_input"],
            fg=self.colors["text"],
            insertbackground=self.colors["text"],
            selectbackground=self.colors["accent"],
            relief=tk.FLAT,
            padx=15,
            pady=15
        )
        self.chat_display.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        self.chat_display.config(state=tk.DISABLED)
        
        # Configure text tags
        self.chat_display.tag_configure("user", foreground=self.colors["accent"])
        self.chat_display.tag_configure("assistant", foreground=self.colors["success"])
        self.chat_display.tag_configure("thinking", foreground=self.colors["thinking"])
        self.chat_display.tag_configure("label", foreground=self.colors["text_dim"])
        self.chat_display.tag_configure("learned", foreground="#fbbf24")
        self.chat_display.tag_configure("status", foreground="#a78bfa")
        self.chat_display.tag_configure("debug", foreground="#6b7280", font=("Consolas", 9))
        self.chat_display.tag_configure("debug_header", foreground="#9ca3af", font=("Consolas", 9, "bold"))
        self.chat_display.tag_configure("section_header", foreground="#60a5fa", font=("Consolas", 10, "bold"))
        
        # Track collapsible sections (message_id -> {section_name -> (start_mark, end_mark, visible)})
        self.collapsible_sections = {}
        self.message_counter = 0
        
        # Input frame
        input_frame = tk.Frame(chat_frame, bg=self.colors["bg"])
        input_frame.pack(fill=tk.X, padx=5, pady=5)
        
        # Text input
        self.chat_input = tk.Text(
            input_frame,
            height=3,
            font=("Consolas", 11),
            bg=self.colors["bg_input"],
            fg=self.colors["text"],
            insertbackground=self.colors["text"],
            selectbackground=self.colors["accent"],
            relief=tk.FLAT,
            padx=10,
            pady=10
        )
        self.chat_input.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.chat_input.bind("<Return>", self.on_send_message)
        self.chat_input.bind("<Shift-Return>", lambda e: None)  # Allow shift+enter for newline
        
        # Send button
        send_btn = ttk.Button(input_frame, text="Send", command=self.send_message)
        send_btn.pack(side=tk.RIGHT, padx=(10, 0))
        
        # Status bar
        self.status_var = tk.StringVar(value="Ready")
        status_label = tk.Label(
            chat_frame,
            textvariable=self.status_var,
            bg=self.colors["bg"],
            fg=self.colors["text_dim"],
            font=("Segoe UI", 9)
        )
        status_label.pack(anchor=tk.W, padx=10)
        
        # Welcome message
        self.append_chat("Welcome! Type a message to start chatting.\n", "label")
        self.append_chat("🎯 Smart Routing: ON - I'll automatically decide when to think deeply and what to learn.\n", "status")
        self.append_chat("💡 Tip: Enable Debug mode to see routing decisions.\n", "label")
    
    def toggle_debug(self):
        """Toggle debug mode"""
        self.debug_var.set(not self.debug_var.get())
        if self.debug_var.get():
            self.debug_btn_text.set("🔍 Debug: ON")
            self.debug_btn.config(fg="#f59e0b")
        else:
            self.debug_btn_text.set("🔍 Debug: OFF")
            self.debug_btn.config(fg=self.colors["text_dim"])
    
    def toggle_smart_routing(self):
        """Toggle smart routing on/off"""
        self.backend.smart_routing = not self.backend.smart_routing
        if self.backend.smart_routing:
            self.smart_routing_btn_text.set("🎯 Smart: ON")
            self.smart_routing_btn.config(fg=self.colors["success"])
            self.auto_learn_btn_text.set("📝 Learn: AUTO")
            self.auto_learn_btn.config(fg=self.colors["text_dim"])
        else:
            self.smart_routing_btn_text.set("🎯 Smart: OFF")
            self.smart_routing_btn.config(fg=self.colors["text_dim"])
            # Update learn button to show manual state
            if self.auto_learn_var.get():
                self.auto_learn_btn_text.set("📝 Learn: ON")
                self.auto_learn_btn.config(fg=self.colors["success"])
            else:
                self.auto_learn_btn_text.set("📝 Learn: OFF")
                self.auto_learn_btn.config(fg=self.colors["text_dim"])
    
    def toggle_thinking(self):
        """Toggle thinking mode on/off - affects model behavior"""
        self.backend.show_thinking = not self.backend.show_thinking
        if self.backend.show_thinking:
            self.thinking_btn_var.set("💭 Thinking: ON")
            self.thinking_btn.config(fg=self.colors["thinking"])
        else:
            self.thinking_btn_var.set("💭 Thinking: OFF")
            self.thinking_btn.config(fg=self.colors["text_dim"])
        # Also sync with settings tab checkbox if it exists
        if hasattr(self, 'thinking_var'):
            self.thinking_var.set(self.backend.show_thinking)
    
    def toggle_auto_learn(self):
        """Toggle auto-learning from conversations"""
        self.auto_learn_var.set(not self.auto_learn_var.get())
        if self.backend.smart_routing:
            # In smart mode, this doesn't do much but show state
            self.auto_learn_btn_text.set("📝 Learn: AUTO")
            self.auto_learn_btn.config(fg=self.colors["text_dim"])
        else:
            if self.auto_learn_var.get():
                self.auto_learn_btn_text.set("📝 Learn: ON")
                self.auto_learn_btn.config(fg=self.colors["success"])
            else:
                self.auto_learn_btn_text.set("📝 Learn: OFF")
                self.auto_learn_btn.config(fg=self.colors["text_dim"])
    
    def clear_chat(self):
        """Clear the chat display"""
        self.chat_display.config(state=tk.NORMAL)
        self.chat_display.delete("1.0", tk.END)
        self.chat_display.config(state=tk.DISABLED)
        self.message_counter = 0
        self.collapsible_sections = {}
        self.append_chat("Chat cleared. Memory is still intact.\n", "label")
    
    def create_memory_tab(self):
        """Create the conversation memory viewer"""
        memory_frame = ttk.Frame(self.notebook)
        self.notebook.add(memory_frame, text="🧠 Conversations")
        
        # Toolbar
        toolbar = tk.Frame(memory_frame, bg=self.colors["bg"])
        toolbar.pack(fill=tk.X, padx=5, pady=5)
        
        ttk.Button(toolbar, text="Refresh", command=self.refresh_conversations).pack(side=tk.LEFT, padx=2)
        ttk.Button(toolbar, text="Delete Selected", style="Danger.TButton", 
                  command=self.delete_selected_conversation).pack(side=tk.LEFT, padx=2)
        ttk.Button(toolbar, text="Wipe All", style="Danger.TButton",
                  command=self.wipe_all_conversations).pack(side=tk.LEFT, padx=2)
        ttk.Button(toolbar, text="Export JSON", command=self.export_conversations).pack(side=tk.RIGHT, padx=2)
        ttk.Button(toolbar, text="Import JSON", command=self.import_conversations).pack(side=tk.RIGHT, padx=2)
        
        # Split view
        paned = tk.PanedWindow(memory_frame, orient=tk.HORIZONTAL, bg=self.colors["bg"], sashwidth=5)
        paned.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Conversation list
        list_frame = tk.Frame(paned, bg=self.colors["bg_secondary"])
        paned.add(list_frame, width=300)
        
        self.convo_listbox = tk.Listbox(
            list_frame,
            font=("Consolas", 10),
            bg=self.colors["bg_input"],
            fg=self.colors["text"],
            selectbackground=self.colors["accent"],
            relief=tk.FLAT,
            activestyle="none"
        )
        self.convo_listbox.pack(fill=tk.BOTH, expand=True)
        self.convo_listbox.bind("<<ListboxSelect>>", self.on_convo_select)
        
        # Conversation detail
        detail_frame = tk.Frame(paned, bg=self.colors["bg"])
        paned.add(detail_frame)
        
        self.convo_detail = scrolledtext.ScrolledText(
            detail_frame,
            wrap=tk.WORD,
            font=("Consolas", 11),
            bg=self.colors["bg_input"],
            fg=self.colors["text"],
            relief=tk.FLAT,
            padx=15,
            pady=15
        )
        self.convo_detail.pack(fill=tk.BOTH, expand=True)
        
        # Add conversation section
        add_frame = tk.LabelFrame(
            memory_frame,
            text="Add Conversation",
            bg=self.colors["bg"],
            fg=self.colors["text"],
            font=("Segoe UI", 10)
        )
        add_frame.pack(fill=tk.X, padx=5, pady=5)
        
        tk.Label(add_frame, text="User:", bg=self.colors["bg"], fg=self.colors["text"]).grid(row=0, column=0, padx=5, pady=5, sticky=tk.W)
        self.add_user_entry = tk.Entry(add_frame, width=50, bg=self.colors["bg_input"], fg=self.colors["text"], insertbackground=self.colors["text"])
        self.add_user_entry.grid(row=0, column=1, padx=5, pady=5, sticky=tk.EW)
        
        tk.Label(add_frame, text="Assistant:", bg=self.colors["bg"], fg=self.colors["text"]).grid(row=1, column=0, padx=5, pady=5, sticky=tk.W)
        self.add_assistant_entry = tk.Entry(add_frame, width=50, bg=self.colors["bg_input"], fg=self.colors["text"], insertbackground=self.colors["text"])
        self.add_assistant_entry.grid(row=1, column=1, padx=5, pady=5, sticky=tk.EW)
        
        ttk.Button(add_frame, text="Add", command=self.add_conversation).grid(row=0, column=2, rowspan=2, padx=10, pady=5)
        
        add_frame.columnconfigure(1, weight=1)
        
        # Store conversation data
        self.convo_data = []
        
        # Initial load
        self.refresh_conversations()
    
    def create_knowledge_tab(self):
        """Create the knowledge base viewer"""
        knowledge_frame = ttk.Frame(self.notebook)
        self.notebook.add(knowledge_frame, text="📚 Knowledge")
        
        # Toolbar
        toolbar = tk.Frame(knowledge_frame, bg=self.colors["bg"])
        toolbar.pack(fill=tk.X, padx=5, pady=5)
        
        ttk.Button(toolbar, text="Refresh", command=self.refresh_knowledge).pack(side=tk.LEFT, padx=2)
        ttk.Button(toolbar, text="Delete Selected", style="Danger.TButton",
                  command=self.delete_selected_knowledge).pack(side=tk.LEFT, padx=2)
        ttk.Button(toolbar, text="Wipe All", style="Danger.TButton",
                  command=self.wipe_all_knowledge).pack(side=tk.LEFT, padx=2)
        ttk.Button(toolbar, text="Export TXT", command=self.export_knowledge).pack(side=tk.RIGHT, padx=2)
        ttk.Button(toolbar, text="Import TXT", command=self.import_knowledge).pack(side=tk.RIGHT, padx=2)
        
        # Knowledge list
        self.knowledge_listbox = tk.Listbox(
            knowledge_frame,
            font=("Consolas", 10),
            bg=self.colors["bg_input"],
            fg=self.colors["text"],
            selectbackground=self.colors["accent"],
            relief=tk.FLAT,
            activestyle="none",
            height=15
        )
        self.knowledge_listbox.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Add knowledge section
        add_frame = tk.LabelFrame(
            knowledge_frame,
            text="Add Knowledge",
            bg=self.colors["bg"],
            fg=self.colors["text"],
            font=("Segoe UI", 10)
        )
        add_frame.pack(fill=tk.X, padx=5, pady=5)
        
        tk.Label(add_frame, text="Fact:", bg=self.colors["bg"], fg=self.colors["text"]).pack(side=tk.LEFT, padx=5)
        self.add_knowledge_entry = tk.Entry(add_frame, width=60, bg=self.colors["bg_input"], fg=self.colors["text"], insertbackground=self.colors["text"])
        self.add_knowledge_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5, pady=5)
        self.add_knowledge_entry.bind("<Return>", lambda e: self.add_knowledge())
        ttk.Button(add_frame, text="Add", command=self.add_knowledge).pack(side=tk.RIGHT, padx=5)
        
        # Store knowledge data
        self.knowledge_data = []
        
        # Initial load
        self.refresh_knowledge()
    
    def create_settings_tab(self):
        """Create settings interface"""
        settings_frame = ttk.Frame(self.notebook)
        self.notebook.add(settings_frame, text="⚙️ Settings")
        
        # Model settings
        model_frame = tk.LabelFrame(
            settings_frame,
            text="Model Settings",
            bg=self.colors["bg"],
            fg=self.colors["text"],
            font=("Segoe UI", 10)
        )
        model_frame.pack(fill=tk.X, padx=10, pady=10)
        
        tk.Label(model_frame, text="Chat Model:", bg=self.colors["bg"], fg=self.colors["text"]).grid(row=0, column=0, padx=10, pady=5, sticky=tk.W)
        self.model_var = tk.StringVar(value=self.backend.model)
        model_entry = tk.Entry(model_frame, textvariable=self.model_var, width=40, bg=self.colors["bg_input"], fg=self.colors["text"], insertbackground=self.colors["text"])
        model_entry.grid(row=0, column=1, padx=10, pady=5, sticky=tk.W)
        
        tk.Label(model_frame, text="Router Model:", bg=self.colors["bg"], fg=self.colors["text"]).grid(row=1, column=0, padx=10, pady=5, sticky=tk.W)
        self.router_model_var = tk.StringVar(value=self.backend.router_model)
        router_entry = tk.Entry(model_frame, textvariable=self.router_model_var, width=40, bg=self.colors["bg_input"], fg=self.colors["text"], insertbackground=self.colors["text"])
        router_entry.grid(row=1, column=1, padx=10, pady=5, sticky=tk.W)
        
        tk.Label(model_frame, text="Embedding Model:", bg=self.colors["bg"], fg=self.colors["text"]).grid(row=2, column=0, padx=10, pady=5, sticky=tk.W)
        self.embed_model_var = tk.StringVar(value=self.backend.embedding_model)
        embed_entry = tk.Entry(model_frame, textvariable=self.embed_model_var, width=40, bg=self.colors["bg_input"], fg=self.colors["text"], insertbackground=self.colors["text"])
        embed_entry.grid(row=2, column=1, padx=10, pady=5, sticky=tk.W)
        
        # Checkboxes frame
        checks_frame = tk.Frame(model_frame, bg=self.colors["bg"])
        checks_frame.grid(row=3, column=0, columnspan=2, padx=10, pady=5, sticky=tk.W)
        
        self.thinking_var = tk.BooleanVar(value=self.backend.show_thinking)
        thinking_check = tk.Checkbutton(
            checks_frame,
            text="Enable thinking mode",
            variable=self.thinking_var,
            bg=self.colors["bg"],
            fg=self.colors["text"],
            selectcolor=self.colors["bg_input"],
            activebackground=self.colors["bg"]
        )
        thinking_check.pack(side=tk.LEFT, padx=(0, 20))
        
        self.smart_routing_settings_var = tk.BooleanVar(value=self.backend.smart_routing)
        smart_check = tk.Checkbutton(
            checks_frame,
            text="Smart routing (auto-decide thinking/learning)",
            variable=self.smart_routing_settings_var,
            bg=self.colors["bg"],
            fg=self.colors["text"],
            selectcolor=self.colors["bg_input"],
            activebackground=self.colors["bg"]
        )
        smart_check.pack(side=tk.LEFT)
        
        ttk.Button(model_frame, text="Apply", command=self.apply_model_settings).grid(row=4, column=0, columnspan=2, padx=10, pady=10)
        
        # Personality editor
        personality_frame = tk.LabelFrame(
            settings_frame,
            text="Personality",
            bg=self.colors["bg"],
            fg=self.colors["text"],
            font=("Segoe UI", 10)
        )
        personality_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        self.personality_text = scrolledtext.ScrolledText(
            personality_frame,
            wrap=tk.WORD,
            font=("Consolas", 10),
            bg=self.colors["bg_input"],
            fg=self.colors["text"],
            insertbackground=self.colors["text"],
            height=15
        )
        self.personality_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        self.personality_text.insert(tk.END, self.backend.personality)
        
        btn_frame = tk.Frame(personality_frame, bg=self.colors["bg"])
        btn_frame.pack(fill=tk.X, padx=5, pady=5)
        
        ttk.Button(btn_frame, text="Save Personality", command=self.save_personality).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_frame, text="Reload from File", command=self.reload_personality).pack(side=tk.LEFT, padx=2)
    
    # === Chat Methods ===
    
    def append_chat(self, text, tag=None):
        """Append text to chat display"""
        self.chat_display.config(state=tk.NORMAL)
        if tag:
            self.chat_display.insert(tk.END, text, tag)
        else:
            self.chat_display.insert(tk.END, text)
        self.chat_display.see(tk.END)
        self.chat_display.config(state=tk.DISABLED)
    
    def on_send_message(self, event):
        """Handle Enter key in chat input"""
        if not event.state & 0x1:  # Shift not pressed
            self.send_message()
            return "break"
    
    def send_message(self):
        """Send message to the model"""
        user_input = self.chat_input.get("1.0", tk.END).strip()
        if not user_input:
            return
        
        # Clear input
        self.chat_input.delete("1.0", tk.END)
        
        # Increment message counter for tracking sections
        self.message_counter += 1
        msg_id = self.message_counter
        
        # Display user message
        self.append_chat("\n👤 You: ", "user")
        self.append_chat(f"{user_input}\n")
        
        # Update status
        self.status_var.set("Processing...")
        
        # Run in thread to avoid blocking UI
        def run_chat():
            thinking_started = False
            content_started = False
            full_response = ""
            routing_info = None
            
            def on_status(status):
                self.root.after(0, lambda: self.status_var.set(status))
            
            def on_routing(classification):
                nonlocal routing_info
                routing_info = classification
                # Show routing debug info if debug mode is on
                if self.debug_var.get():
                    self.root.after(0, lambda: self.show_routing_debug(classification, msg_id))
            
            def on_thinking(text):
                nonlocal thinking_started
                if not thinking_started:
                    thinking_started = True
                    if self.debug_var.get():
                        self.root.after(0, lambda: self.append_chat("\n┌─ 💭 Thinking ─────────────────────────\n", "section_header"))
                    else:
                        self.root.after(0, lambda: self.append_chat("\n💭 ", "thinking"))
                self.root.after(0, lambda t=text: self.append_chat(t, "thinking"))
            
            def on_content(text):
                nonlocal thinking_started, content_started, full_response
                if not content_started:
                    content_started = True
                    if thinking_started:
                        if self.debug_var.get():
                            self.root.after(0, lambda: self.append_chat("\n└────────────────────────────────────────\n", "section_header"))
                        self.root.after(0, lambda: self.append_chat("\n🤖 ", "assistant"))
                    else:
                        self.root.after(0, lambda: self.append_chat("\n🤖 ", "assistant"))
                full_response += text
                self.root.after(0, lambda t=text: self.append_chat(t))
            
            def on_done(response, extracted_facts):
                self.root.after(0, lambda: self.append_chat("\n"))
                self.root.after(0, lambda: self.status_var.set("Ready"))
                
                # Store extracted facts directly (no separate extraction call needed)
                facts_to_store = []
                if self.backend.smart_routing:
                    # Smart routing already extracted facts
                    facts_to_store = extracted_facts
                elif self.auto_learn_var.get() and response:
                    # Manual learn mode - do a quick extraction
                    # (This path only triggers if smart routing is OFF and Learn is ON)
                    pass  # For now, manual mode without smart routing won't extract
                
                # Store facts and show them in chat
                for fact in facts_to_store:
                    self.backend.store_knowledge(fact, source="auto-learned")
                    self.root.after(0, lambda f=fact: self.append_chat(f"\n📝 Learned: {f}\n", "learned"))
                
                if facts_to_store:
                    self.root.after(0, self.refresh_knowledge)
            
            self.backend.chat_stream(
                user_input,
                on_thinking=on_thinking,
                on_content=on_content,
                on_done=on_done,
                on_status=on_status,
                on_routing=on_routing
            )
        
        thread = threading.Thread(target=run_chat, daemon=True)
        thread.start()
    
    def show_routing_debug(self, classification, msg_id):
        """Show routing debug info in chat"""
        self.append_chat("\n┌─ 🎯 Routing Debug ─────────────────────\n", "debug_header")
        
        # Thinking classification
        thinking_icon = "✓" if classification['needs_thinking'] else "✗"
        self.append_chat(f"│ 💭 needs_thinking: {thinking_icon} ({classification['thinking_raw']})\n", "debug")
        self.append_chat(f"│    └─ {classification['thinking_time_ms']:.0f}ms\n", "debug")
        
        # Facts classification  
        facts_icon = "✓" if classification['contains_facts'] else "✗"
        self.append_chat(f"│ 📝 contains_facts: {facts_icon}\n", "debug")
        self.append_chat(f"│    └─ {classification['facts_time_ms']:.0f}ms\n", "debug")
        
        # Show extracted facts
        extracted = classification.get('extracted_facts', [])
        if extracted:
            self.append_chat(f"│ 📋 Extracted facts:\n", "debug")
            for fact in extracted:
                self.append_chat(f"│    • {fact}\n", "debug")
        
        # Raw response (truncated)
        raw = classification.get('facts_raw', '')
        if len(raw) > 60:
            raw = raw[:60] + "..."
        self.append_chat(f"│ 📄 Raw: {raw}\n", "debug")
        
        # Total time
        self.append_chat(f"│ ⏱️  Total routing: {classification['total_time_ms']:.0f}ms\n", "debug")
        
        # Errors if any
        if classification.get('errors'):
            for err in classification['errors']:
                self.append_chat(f"│ ⚠️ Error: {err}\n", "debug")
        
        self.append_chat("└────────────────────────────────────────\n", "debug_header")
    
    # === Memory Methods ===
    
    def refresh_conversations(self):
        """Refresh conversation list"""
        self.convo_listbox.delete(0, tk.END)
        self.convo_data = self.backend.get_all_conversations()
        
        for doc_id, doc in self.convo_data:
            # Show truncated preview
            preview = doc[:50].replace("\n", " ") + "..."
            self.convo_listbox.insert(tk.END, preview)
    
    def on_convo_select(self, event):
        """Display selected conversation"""
        selection = self.convo_listbox.curselection()
        if selection:
            idx = selection[0]
            doc_id, doc = self.convo_data[idx]
            self.convo_detail.delete("1.0", tk.END)
            self.convo_detail.insert(tk.END, f"ID: {doc_id}\n\n{doc}")
    
    def delete_selected_conversation(self):
        """Delete selected conversation"""
        selection = self.convo_listbox.curselection()
        if selection:
            idx = selection[0]
            doc_id, _ = self.convo_data[idx]
            if messagebox.askyesno("Confirm", f"Delete this conversation?"):
                self.backend.delete_conversation(doc_id)
                self.refresh_conversations()
                self.convo_detail.delete("1.0", tk.END)
    
    def wipe_all_conversations(self):
        """Wipe all conversations"""
        if messagebox.askyesno("Confirm", "Delete ALL conversations? This cannot be undone."):
            self.backend.wipe_conversations()
            self.refresh_conversations()
            self.convo_detail.delete("1.0", tk.END)
    
    def add_conversation(self):
        """Add a conversation manually"""
        user_msg = self.add_user_entry.get().strip()
        assistant_msg = self.add_assistant_entry.get().strip()
        
        if user_msg and assistant_msg:
            self.backend.store_conversation(user_msg, assistant_msg)
            self.add_user_entry.delete(0, tk.END)
            self.add_assistant_entry.delete(0, tk.END)
            self.refresh_conversations()
            messagebox.showinfo("Success", "Conversation added!")
    
    def import_conversations(self):
        """Import conversations from JSON file"""
        filepath = filedialog.askopenfilename(
            title="Select JSON file",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
        )
        if filepath:
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    conversations = json.load(f)
                for convo in conversations:
                    self.backend.store_conversation(convo["user"], convo["assistant"])
                self.refresh_conversations()
                messagebox.showinfo("Success", f"Imported {len(conversations)} conversations!")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to import: {str(e)}")
    
    def export_conversations(self):
        """Export conversations to JSON file"""
        filepath = filedialog.asksaveasfilename(
            title="Save conversations as",
            defaultextension=".json",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
        )
        if filepath:
            try:
                conversations = []
                for doc_id, doc in self.backend.get_all_conversations():
                    # Parse the stored format "User: ...\nAssistant: ..."
                    parts = doc.split("\nAssistant: ", 1)
                    if len(parts) == 2:
                        user_msg = parts[0].replace("User: ", "", 1)
                        assistant_msg = parts[1]
                        conversations.append({
                            "id": doc_id,
                            "user": user_msg,
                            "assistant": assistant_msg
                        })
                with open(filepath, "w", encoding="utf-8") as f:
                    json.dump(conversations, f, indent=2, ensure_ascii=False)
                messagebox.showinfo("Success", f"Exported {len(conversations)} conversations!")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to export: {str(e)}")
    
    # === Knowledge Methods ===
    
    def refresh_knowledge(self):
        """Refresh knowledge list"""
        self.knowledge_listbox.delete(0, tk.END)
        self.knowledge_data = self.backend.get_all_knowledge()
        
        for doc_id, doc in self.knowledge_data:
            self.knowledge_listbox.insert(tk.END, doc)
    
    def delete_selected_knowledge(self):
        """Delete selected knowledge"""
        selection = self.knowledge_listbox.curselection()
        if selection:
            idx = selection[0]
            doc_id, _ = self.knowledge_data[idx]
            if messagebox.askyesno("Confirm", "Delete this fact?"):
                self.backend.delete_knowledge(doc_id)
                self.refresh_knowledge()
    
    def wipe_all_knowledge(self):
        """Wipe all knowledge"""
        if messagebox.askyesno("Confirm", "Delete ALL knowledge? This cannot be undone."):
            self.backend.wipe_knowledge()
            self.refresh_knowledge()
    
    def add_knowledge(self):
        """Add knowledge manually"""
        fact = self.add_knowledge_entry.get().strip()
        if fact:
            self.backend.store_knowledge(fact)
            self.add_knowledge_entry.delete(0, tk.END)
            self.refresh_knowledge()
    
    def import_knowledge(self):
        """Import knowledge from text file"""
        filepath = filedialog.askopenfilename(
            title="Select text file",
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")]
        )
        if filepath:
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    facts = [line.strip() for line in f if line.strip()]
                for fact in facts:
                    self.backend.store_knowledge(fact)
                self.refresh_knowledge()
                messagebox.showinfo("Success", f"Imported {len(facts)} facts!")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to import: {str(e)}")
    
    def export_knowledge(self):
        """Export knowledge to text file"""
        filepath = filedialog.asksaveasfilename(
            title="Save knowledge as",
            defaultextension=".txt",
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")]
        )
        if filepath:
            try:
                facts = [doc for _, doc in self.backend.get_all_knowledge()]
                with open(filepath, "w", encoding="utf-8") as f:
                    f.write("\n".join(facts))
                messagebox.showinfo("Success", f"Exported {len(facts)} facts!")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to export: {str(e)}")
    
    # === Settings Methods ===
    
    def apply_model_settings(self):
        """Apply model settings and save to disk"""
        self.backend.model = self.model_var.get()
        self.backend.router_model = self.router_model_var.get()
        self.backend.embedding_model = self.embed_model_var.get()
        self.backend.show_thinking = self.thinking_var.get()
        self.backend.smart_routing = self.smart_routing_settings_var.get()
        
        # Save settings to disk
        self.backend.save_config()
        
        # Sync UI buttons with settings
        if self.backend.show_thinking:
            self.thinking_btn_var.set("💭 Thinking: ON")
            self.thinking_btn.config(fg=self.colors["thinking"])
        else:
            self.thinking_btn_var.set("💭 Thinking: OFF")
            self.thinking_btn.config(fg=self.colors["text_dim"])
        
        if self.backend.smart_routing:
            self.smart_routing_btn_text.set("🎯 Smart: ON")
            self.smart_routing_btn.config(fg=self.colors["success"])
            self.smart_routing_var.set(True)
        else:
            self.smart_routing_btn_text.set("🎯 Smart: OFF")
            self.smart_routing_btn.config(fg=self.colors["text_dim"])
            self.smart_routing_var.set(False)
        
        messagebox.showinfo("Success", "Settings applied and saved!")
    
    def save_personality(self):
        """Save personality to file"""
        text = self.personality_text.get("1.0", tk.END).strip()
        self.backend.save_personality(text)
        messagebox.showinfo("Success", "Personality saved!")
    
    def reload_personality(self):
        """Reload personality from file"""
        self.backend.reload_personality()
        self.personality_text.delete("1.0", tk.END)
        self.personality_text.insert(tk.END, self.backend.personality)
    
    def on_close(self):
        """Handle window close"""
        self.root.destroy()


def main():
    root = tk.Tk()
    app = CompanionApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
