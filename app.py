import transformers
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import webbrowser
import os
import re 
from dotenv import load_dotenv 
import smtplib 
import ssl 
from email.message import EmailMessage 
import traceback
import chromadb
from sentence_transformers import SentenceTransformer

# --- 1. Flask App Setup & Load Env Vars ---
load_dotenv() 
app = Flask(__name__)
CORS(app)

# --- 2. Email Configuration ---
SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT = 465
SENDER_EMAIL = os.getenv("SENDER_EMAIL")
SENDER_PASSWORD = os.getenv("SENDER_PASSWORD")
DEFAULT_EXPERT_EMAIL = "default-fallback@yourcompany.com" # <--- CHANGE TO REAL EMAIL

# --- 3. Parse Contact Emails ---
def parse_contact_emails(contact_file=os.path.join("data", "contact.txt")): 
    """Reads contact.txt and extracts City -> Email mappings."""
    contact_map = {}
    try:
        with open(contact_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if ':' in line and not line.startswith('#'):
                    parts = line.split(':', 1)
                    city = parts[0].strip().lower()
                    emails = [email.strip() for email in parts[1].split(',') if email.strip()]
                    if city and emails:
                        contact_map[city] = emails
                        print(f"Parsed contact: {city} -> {', '.join(emails)}")
    except FileNotFoundError:
        print(f"Warning: contact.txt not found. Location-based email routing will not work.")
    except Exception as e:
        print(f"Error parsing contact.txt: {e}")
    return contact_map

print("Parsing contact email addresses...")
CONTACT_EMAIL_MAP = parse_contact_emails()
print(f"Loaded {len(CONTACT_EMAIL_MAP)} location contacts.")

# --- 4. Email Sending Function ---
def send_lead_email(history_list, recipient_emails):
    """Extracts details, cleans them, and sends email to a list of recipients."""
    print("\n--- ENTERING send_lead_email ---")
    print(f"Attempting to send to: {recipient_emails}")

    if not all([SENDER_EMAIL, SENDER_PASSWORD]):
        print("Sender email credentials not set. Skipping email.")
        return False
    if not recipient_emails:
        print("No recipient emails provided. Skipping email.")
        return False

    try:
        ai_confirmation_message = history_list[-1]['content'] 
        user_details_raw_message = history_list[-2]['content'] 
        original_user_query = "Could not parse original query."
        if len(history_list) >= 4:
            for msg in reversed(history_list[:-2]):
                if msg['role'] == 'user':
                    original_user_query = msg['content']
                    break

        name_match = re.search(r"Name:\s*([^,]+)", ai_confirmation_message, re.IGNORECASE)
        email_match = re.search(r"Email:\s*([^,]+)", ai_confirmation_message, re.IGNORECASE)
        phone_match = re.search(r"Phone:\s*([^,]+)", ai_confirmation_message, re.IGNORECASE)
        location_match = re.search(r"Location:\s*([\w\s]+?)(?:[.,\[]|$)", ai_confirmation_message, re.IGNORECASE)
        reason_match = re.search(r"Remark:\s*([\w\s].*?)(?:[.,\[]|$)", ai_confirmation_message, re.IGNORECASE)

        # Fallback Extraction
        if not email_match:
            email_match = re.search(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+", ai_confirmation_message)
        if not phone_match:
            phone_match = re.search(r"\b\d{7,15}\b", ai_confirmation_message)
        if not location_match:
            for city in CONTACT_EMAIL_MAP.keys():
                if re.search(rf"\b{re.escape(city)}\b", ai_confirmation_message, re.IGNORECASE):
                    location_match = re.match(rf"({re.escape(city)})", city, re.IGNORECASE)
                    break
        if not name_match and email_match:
            possible_name = ai_confirmation_message.split(email_match.group(0))[0].strip().split()[:2]
            if possible_name:
                name_match = re.match(r"(.+)", " ".join(possible_name))

        name = name_match.group(1).strip() if name_match else 'Not Provided'
        email = email_match.group(1).strip() if email_match else 'Not Provided'
        phone = phone_match.group(1).strip() if phone_match else 'Not Provided'
        location = location_match.group(1).strip().replace("[USER_DETAILS_COLLECTED]", "").strip() if location_match else 'Not Provided'
        reason = reason_match.group(1).strip().replace("[USER_DETAILS_COLLECTED]", "").strip() if reason_match else 'Not Provided'

        user_details_text = f"Name: {name}\nEmail: {email}\nPhone: {phone}\nLocation: {location}\nRemark: {reason}"
        category = history_list[0].get('category', 'N/A')
        subject = f"Chatbot Lead ({category}): {location}"
        body = f"A new lead requires follow-up:\n\n--- User Details ---\n{user_details_text}\n\n--- User's Original Query ---\n\"{original_user_query}\"" 

        em = EmailMessage()
        em['From'] = SENDER_EMAIL
        em['To'] = ", ".join(recipient_emails)
        em['Subject'] = subject
        em.set_content(body)

        context = ssl.create_default_context()
        with smtplib.SMTP_SSL(SMTP_SERVER, SMTP_PORT, context=context) as smtp:
            smtp.login(SENDER_EMAIL, SENDER_PASSWORD)
            smtp.send_message(em)
        print(f"Successfully sent lead notification email to: {', '.join(recipient_emails)}")
        return True
    except Exception as e:
        print(f"Error sending email: {e}")
        return False

# --- 5. Load Embedding Model & Vector DB ---
print("Loading embedding model for RAG...")
# Assuming you still want to use local embeddings for speed, or change this too if needed
# If using HuggingFace directly for embeddings, use just the model name
EMBEDDING_MODEL_ID = 'sentence-transformers/all-MiniLM-L6-v2' 
VECTOR_DB_PATH = "vector_db"
COLLECTION_NAME = "ics_docs"
collection = None
embedding_model = None

try:
    embedding_device = 'cuda' if torch.cuda.is_available() else 'cpu'
    embedding_model = SentenceTransformer(EMBEDDING_MODEL_ID, device=embedding_device) # Loads from HF Hub
    print(f"Embedding model loaded on {embedding_device}.")

    print(f"Connecting to Vector DB at: {VECTOR_DB_PATH}...")
    vector_db_client = chromadb.PersistentClient(path=VECTOR_DB_PATH)
    collection = vector_db_client.get_collection(name=COLLECTION_NAME)
    print(f"Connected to ChromaDB collection '{COLLECTION_NAME}' with {collection.count()} items.")
except Exception as e:
    print(f"FATAL ERROR connecting to Vector DB or loading embedding model: {e}")


# --- 6. Load Llama 3 Model (FROM HUGGING FACE) ---
print("Loading Llama 3 8B Instruct model from Hugging Face... Please wait.")

# --- UPDATED MODEL ID ---
model_id = "meta-llama/Meta-Llama-3-8B-Instruct" 
# ------------------------

pipeline = None
try:
    # Note: This requires being logged in via `huggingface-cli login` 
    # OR having HF_TOKEN environment variable set in .env
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        load_in_4bit=True, # Requires bitsandbytes
    )
    pipeline = transformers.pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
    )
    print("Llama 3 model loaded successfully from Hugging Face! Server is ready.")
except Exception as e:
    print(f"FATAL ERROR loading Llama 3 model: {e}")
print("-" * 30)

# --- 7. Flask Routes ---
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/chat", methods=["POST"])
def chat():
    # Check if models/DB loaded correctly
    if not collection or not embedding_model or not pipeline:
         return jsonify({"error": "Chatbot service is temporarily unavailable. Models or DB failed to load."}), 503

    data = request.get_json()
    history = data.get("history")
    category = data.get("category", "unknown")

    if not history:
        return jsonify({"error": "Missing history"}), 400

    try:
        # --- Check if previous turn asked for details ---
        previous_ai_asked_for_details = False
        asking_phrases = ["Could I please get your full name", "connect you with one of our human experts"]
        
        if len(history) >= 2 and history[-2]['role'] == 'model':
            ai_text = history[-2]['parts'][0]['text']
            if any(phrase in ai_text for phrase in asking_phrases):
                previous_ai_asked_for_details = True
                print("INFO: Detected previous turn asked for details.")

        # --- CASE 1: User just provided details (Bypass AI) ---
        if previous_ai_asked_for_details:
            print("INFO: User provided details. Triggering email and sending confirmation directly.")
            
            target_emails = [DEFAULT_EXPERT_EMAIL]
            last_user_msg_text = history[-1]['parts'][0]['text']

            location_extracted = None
            words = last_user_msg_text.split()
            if words:
                 for word in reversed(words[-3:]):
                     loc_candidate = word.lower().strip('.,?!')
                     if loc_candidate in CONTACT_EMAIL_MAP:
                         location_extracted = loc_candidate
                         break
            
            if location_extracted:
                 target_emails = CONTACT_EMAIL_MAP[location_extracted]
                 print(f"DEBUG: Extracted location '{location_extracted}'. Routing to: {target_emails}")
            else:
                 print("DEBUG: Could not parse location reliably from user msg, using default email.")

            history_for_email = [{"role": "system", "content": "", "category": category}] + history + [{"role": "assistant", "content": "Thank you! Our team will be in touch shortly."}]
            
            send_lead_email(history_for_email, target_emails)

            return jsonify({"reply": "Thank you! Our team will be in touch shortly."})

        # --- CASE 2: Normal RAG Flow ---
        else:
            user_query = history[-1]['parts'][0]['text']
            query_for_retrieval = user_query

            if len(history) > 1 and len(user_query.split()) < 7 and history[-2]['role'] == 'model':
                 context_topic = ""
                 prev_ai_text = history[-2]['parts'][0]['text']
                 match = re.search(r"(ISO\s*[\d/:]+)", prev_ai_text, re.IGNORECASE)
                 if match: context_topic = match.group(1)
                 if context_topic:
                      query_for_retrieval = f"{context_topic}: {user_query}"

            query_embedding = embedding_model.encode(query_for_retrieval).tolist()
            results = collection.query(query_embeddings=[query_embedding], n_results=10)
            retrieved_chunks = results.get('documents', [[]])[0]
            
            print("\n--- Retrieved Chunks ---")
            if retrieved_chunks:
                for i, chunk in enumerate(retrieved_chunks): print(f"CHUNK {i+1}: {chunk[:100]}...")
            else: print("No chunks retrieved.")
            print("--- End Retrieved Chunks ---\n")

            if retrieved_chunks:
                context_string = "\n\n---\n\n".join(retrieved_chunks)
                # Correct Prompt Structure with Rules First
                system_prompt = f"""**CRITICAL RULE 1:** If the user asks about price, cost, fees, quotes, or scheduling, IGNORE any other text and respond ONLY with: "For specific pricing and scheduling, I'll need to connect you with one of our human experts. Could I please get your full name, email, phone number, your city/region, and a brief reason for contacting us?" DO NOT provide ANY numbers or estimates yourself.

**CRITICAL RULE 2:** If the user provides details (name, email, phone, location, reason/remark) after you have asked for them, your ONLY response MUST be: "Thank you! Our team will be in touch shortly. [USER_DETAILS_COLLECTED]" (Include the tag exactly).

**GENERAL TASK:** You are IRA, an AI assistant for ICS. Answer other user questions based *strictly* and *only* on the 'Relevant Information' provided below.
- **Formatting:** Use Markdown. Use bullet points or numbered lists for items/steps. Use bold for emphasis.
- **Accuracy:** If the answer is not in 'Relevant Information', say "I do not have that information." Do not use external knowledge.

--- Relevant Information ---
{context_string}
--- End of Information ---"""
            else:
                system_prompt = """**CRITICAL RULE 1:** If the user asks about price, cost, fees, quotes, or scheduling, respond ONLY with: "For specific pricing and scheduling, I'll need to connect you with one of our human experts. Could I please get your full name, email, phone number, your city/region, and a brief reason for contacting us?"

**GENERAL TASK:** You are IRA, a helpful AI assistant for ICS. Answer other user questions. If you don't know the answer, say "I do not have that information." """

            messages = [{"role": "system", "content": system_prompt}]
            for msg in history:
                role = "assistant" if msg['role'] == 'model' else msg['role']
                messages.append({"role": role, "content": msg['parts'][0]['text']})

            prompt_string = pipeline.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            terminators = [pipeline.tokenizer.eos_token_id, pipeline.tokenizer.convert_tokens_to_ids("<|eot_id|>")]
            
            outputs = pipeline(
                prompt_string, max_new_tokens=2048,
                eos_token_id=terminators,
                do_sample=True, temperature=0.6, top_p=0.9,
                pad_token_id=pipeline.tokenizer.eos_token_id
            )
            ai_message = outputs[0]["generated_text"][len(prompt_string):].strip()
            print(f"\nDEBUG: Raw AI Message Received:\n'''\n{ai_message[:100]}...\n'''")

            # Redundant check for trigger in case AI handles it (though bypass is safer)
            if "[USER_DETAILS_COLLECTED]" in ai_message or "thank you! our team will be in touch shortly" in ai_message.lower():
                 # ... (Logic similar to above bypass, but usually the bypass catches it first)
                 pass 

            return jsonify({"reply": ai_message})

    except Exception as e:
        print(f"An error occurred in /api/chat: {e}")
        print(traceback.format_exc())
        return jsonify({"error": "Sorry, something went wrong."}), 500

@app.route("/debug/status")
def debug_status():
    return jsonify({
        "embedding_model_loaded": bool(embedding_model),
        "vector_db_connected": bool(collection),
        "pipeline_ready": bool(pipeline)
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=80, debug=False)