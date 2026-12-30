# ==========================================
# BACKEND IMPORTS
# ==========================================

from pathlib import Path

import networkx as nx

from dotenv import load_dotenv

from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_openai import OpenAIEmbeddings, ChatOpenAI

from langchain_community.vectorstores import FAISS
# Get the main project folder (Build_1)
BASE_DIR = Path(__file__).resolve().parent.parent


# ==========================================
# STEP 20.3: INITIALIZE BACKEND RESOURCES
# ==========================================

# Load environment variables from .env
load_dotenv(BASE_DIR / ".env")

# Configure embedding model
embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small"
)

# Configure Chat LLM
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

print("Backend resources configured successfully!")


# ==========================================
# STEP 20.4: LOAD EXISTING KNOWLEDGE GRAPH
# ==========================================

graph_file = BASE_DIR / "knowledge_graph" / "tnau_schemes_graph.graphml"

if graph_file.exists():

    loaded_graph = nx.read_graphml(graph_file)

    print("\nKnowledge Graph loaded successfully!")

    print("Total nodes:", loaded_graph.number_of_nodes())

    print("Total edges:", loaded_graph.number_of_edges())

else:

    raise FileNotFoundError(
        "Knowledge Graph file not found!"
    )

# ==========================================
# STEP 20.5: LOAD AND SPLIT MARKDOWN DOCUMENT
# ==========================================

file_path = BASE_DIR / "data" / "processed" / "tnau_paddy_schemes.md"

# Read Markdown content
with open(file_path, "r", encoding="utf-8") as file:
    document_text = file.read()

print("\nMarkdown document loaded successfully!")

# Configure text splitter
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1500,
    chunk_overlap=200
)

# Split document into chunks
chunks = splitter.create_documents([document_text])

print("Total chunks created:", len(chunks))

# ==========================================
# STEP: Create or Load FAISS Vector Database
# ==========================================

faiss_folder = BASE_DIR / "vector_store" / "faiss_index"

if Path(faiss_folder).exists():

    print("Loading existing FAISS database...")

    vector_db = FAISS.load_local(
        faiss_folder,
        embeddings,
        allow_dangerous_deserialization=True
    )

else:

    print("Creating new FAISS database...")

    vector_db = FAISS.from_documents(chunks, embeddings)

    vector_db.save_local(faiss_folder)

print("FAISS database is ready!")

# ==========================================
# STEP 20.7: TRADITIONAL RAG RETRIEVAL
# ==========================================

def retrieve_rag_documents(question, top_k=4):

    retrieved_docs = vector_db.similarity_search(
        question,
        k=top_k
    )

    return retrieved_docs


# Find nodes matching the user question
def find_relevant_nodes(question, graph):

    question_words = question.lower().split()

    relevant_nodes = []

    # Convert plural words into simple singular forms
    normalized_words = []

    for word in question_words:

        if word.endswith("ies"):
            word = word[:-3] + "y"

        elif word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]

        normalized_words.append(word)

    # Words that should not be used for matching
    stop_words = ["what", "which", "are", "for", "the",
                  "who", "under", "with", "from"]

    for node in graph.nodes:

        node_name = node.lower()

        for word in normalized_words:

            if word not in stop_words and len(word) > 3:

                if word in node_name:

                    relevant_nodes.append(node)

                    break

    return relevant_nodes

# Retrieve incoming and outgoing relationships
def get_related_information(matched_nodes, graph):

    related_information = []

    for node in matched_nodes:

        # Get outgoing relationships
        for source, target, data in graph.out_edges(node, data=True):

            relationship = data.get("relation", "RELATED_TO")

            information = f"{source} --{relationship}--> {target}"

            related_information.append(information)

        # Get incoming relationships
        for source, target, data in graph.in_edges(node, data=True):

            relationship = data.get("relation", "RELATED_TO")

            information = f"{source} --{relationship}--> {target}"

            related_information.append(information)

    # Remove duplicate relationships
    related_information = list(set(related_information))

    return related_information

# ==========================================
# STEP 20.8: KNOWLEDGE GRAPH RETRIEVAL
# ==========================================

def retrieve_kg_information(question):

    # Find relevant nodes
    matched_nodes = find_relevant_nodes(
        question,
        loaded_graph
    )
    print("DEBUG - Matched nodes:", matched_nodes)
    print("DEBUG - Total matched nodes:", len(matched_nodes))

    # Retrieve connected relationships
    related_facts = get_related_information(
        matched_nodes,
        loaded_graph
    )
    print("DEBUG - Retrieved relationships:", related_facts)
    print("DEBUG - Total relationships:", len(related_facts))

    # Convert relationships into text
    kg_context = "\n".join(related_facts)

    return kg_context

# ==========================================
# STEP 20.9: ANSWER GENERATION FUNCTIONS
# ==========================================

# Traditional RAG Answer
def generate_rag_answer(question, retrieved_docs):

    rag_context = "\n\n".join(
        doc.page_content for doc in retrieved_docs
    )

    prompt = f"""
    You are an agricultural scheme assistant.

    Answer using only the provided document context.

    Context:
    {rag_context}

    Question:
    {question}

    If information is unavailable, say so.
    Answer in the same language as the question.
    """

    response = llm.invoke(prompt)

    return response.content


# Knowledge Graph Answer
def generate_kg_answer(question, kg_context):

    prompt = f"""
    You are an agricultural scheme assistant.

    Answer the user's question using the provided Knowledge Graph information.

    Knowledge Graph Information:
    {kg_context}

    Question:
    {question}

    Instructions:
    1. Carefully examine all the relationships provided.
    2. Explain relevant schemes, subsidies, machinery and eligibility details.
    3. Use the relationship information to construct a clear answer.
    4. Do not ignore relevant information present in the graph.
    5. Do not invent facts, amounts or eligibility conditions.
    6. If some details are missing, explain what is available
       and clearly mention which details are unavailable.
    7. Only say "Information unavailable" if the graph
       contains no relevant information for the question.
    8. Answer in the same language as the user's question.

    """

    response = llm.invoke(prompt)

    return response.content


# Hybrid RAG Answer
def generate_hybrid_answer(question, retrieved_docs, kg_context):

    rag_context = "\n\n".join(
        doc.page_content for doc in retrieved_docs
    )

    prompt = f"""
    You are an agricultural scheme assistant.

    Use both Traditional RAG and Knowledge Graph information
    to answer the user's question.

    Traditional RAG Context:
    {rag_context}

    Knowledge Graph Context:
    {kg_context}

    User Question:
    {question}

    Instructions:

    1. Understand the user's question carefully.
    2. Combine relevant information from both sources.
    3. Give priority to factual information in the provided contexts.
    4. Do not invent subsidy amounts, schemes or eligibility conditions.
    5. If information is missing, clearly mention it.
    6. Identify the language used in the USER QUESTION.
    7. Answer exclusively in that language.
    8. Do not use the language of the retrieved documents
       as the response language unless it matches the question.
    9. If the question is in English, answer in English.
    10. If the question is in Tamil, answer in Tamil.
    11. If the question is in Tanglish, answer in Tanglish.

    Provide a clear and well-structured answer.
    """

    response = llm.invoke(prompt)

    return response.content

# ==========================================
# STEP 20.10: MAIN PIPELINE CONTROLLER
# ==========================================

def process_question(question, answer_mode, top_k=4):

    # Traditional RAG
    if answer_mode == "Traditional RAG":

        retrieved_docs = retrieve_rag_documents(
            question,
            top_k
        )

        answer = generate_rag_answer(
            question,
            retrieved_docs
        )

        return answer, "Traditional RAG"

    # Knowledge Graph
    elif answer_mode == "Knowledge Graph":

        kg_context = retrieve_kg_information(question)

        answer = generate_kg_answer(
            question,
            kg_context
        )

        return answer, "Knowledge Graph"

    # Hybrid RAG
    elif answer_mode == "Hybrid (Both)":

        retrieved_docs = retrieve_rag_documents(
            question,
            top_k
        )

        kg_context = retrieve_kg_information(question)

        answer = generate_hybrid_answer(
            question,
            retrieved_docs,
            kg_context
        )

        return answer, "Hybrid (Both)"

    else:
        return "Invalid retrieval mode selected.", "None"

