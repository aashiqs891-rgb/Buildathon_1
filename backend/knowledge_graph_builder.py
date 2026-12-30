
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
# Knowledge Graph libraries
import networkx as nx
from langchain_experimental.graph_transformers import LLMGraphTransformer


# Get the main project folder (Build_1)
BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")

# =====================================
# STEP 1: LOAD MARKDOWN DOCUMENT
# =====================================

# File location
file_path = BASE_DIR / "data" / "processed" / "tnau_paddy_schemes.md"

# Open and read the Markdown file
with open(file_path, "r", encoding="utf-8") as file:
    document_text = file.read()

# Display basic information
print("Document loaded successfully!")

print("Total characters:", len(document_text))

print("\nFirst 500 characters:")
print(document_text[:500])

# =====================================
# STEP 2: SPLIT DOCUMENT INTO CHUNKS
# =====================================

# Configure the text splitter
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1500,
    chunk_overlap=200
)

# Split the document into smaller chunks
chunks = splitter.create_documents([document_text])

# Display chunk information
print("\nDocument splitting completed!")

print("Total chunks created:", len(chunks))

print("\nFirst chunk:")
print(chunks[0].page_content)

# =====================================
# STEP 3: CONFIGURE EMBEDDING MODEL
# =====================================

# Create the embedding model
embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small"
)

print("\nEmbedding model configured successfully!")

# =====================================
# STEP 7: CONFIGURE CHAT MODEL
# =====================================

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

print("Chat model configured successfully!")

# =====================================
# STEP 4: GENERATE EMBEDDING
# =====================================

# Select the first document chunk
sample_text = chunks[0].page_content

# Convert the text into a numerical vector
sample_vector = embeddings.embed_query(sample_text)

# Display embedding information
print("\nEmbedding generated successfully!")

print("Vector dimensions:", len(sample_vector))

print("First 10 vector values:", sample_vector[:10])


# =====================================
# STEP 5: CREATE FAISS VECTOR DATABASE
# =====================================

vector_db = FAISS.from_documents(chunks, embeddings)

print("FAISS Vector Database created successfully!")
print("Total vectors stored:", vector_db.index.ntotal)

# ==========================================
# STEP 6: TEST VECTOR SEARCH
# ==========================================

# Sample question from a farmer
question = "What subsidies are available for paddy farmers?"

# Search FAISS for the 4 most relevant chunks
retrieved_docs = vector_db.similarity_search(
    question,
    k=4
)

# Display the retrieved information
print("\nRelevant documents retrieved:")

for index, doc in enumerate(retrieved_docs):

    print("\n--------------------------------")
    print("Document:", index + 1)
    print("--------------------------------")

    print(doc.page_content)


# ==========================================
# STEP 8: GENERATE ANSWER USING LLM
# ==========================================

def generate_answer(question, retrieved_docs):

    # Combine retrieved document chunks
    context = "\n\n".join(
        doc.page_content for doc in retrieved_docs
    )

    # Create instructions for the LLM
    prompt = f"""
    You are an agricultural scheme assistant.

    Answer the user's question using only the
    information provided in the context.

    If the information is not available,
    clearly say that you could not find it.

    Context:
    {context}

    User Question:
    {question}

    Provide a clear and helpful answer.
    """

    # Send the prompt to the LLM
    response = llm.invoke(prompt)

    return response.content

# Test answer generation

answer = generate_answer(question, retrieved_docs)

print("\n========== LLM ANSWER ==========\n")
print(answer)

# ==========================================
# STEP 10: CONFIGURE KNOWLEDGE GRAPH TRANSFORMER
# ==========================================

graph_transformer = LLMGraphTransformer(
    llm=llm,

    allowed_nodes=[
        "Scheme",
        "FarmerGroup",
        "Subsidy",
        "Machinery",
        "Department",
        "District",
        "Officer"
    ],

    allowed_relationships=[
        "ELIGIBLE_FOR",
        "OFFERS_SUBSIDY",
        "COVERS_MACHINERY",
        "MANAGED_BY",
        "OPERATES_IN",
        "CONTACT_OFFICER"
    ]
)

print("\nKnowledge Graph Transformer configured successfully!")

# ==========================================
# STEP 11: EXTRACT KNOWLEDGE GRAPH
# ==========================================

graph_documents = graph_transformer.convert_to_graph_documents(chunks)

print("\nKnowledge Graph extraction completed!")

print("Total graph documents:", len(graph_documents))

total_nodes = sum(len(doc.nodes) for doc in graph_documents)

total_relationships = sum(
    len(doc.relationships) for doc in graph_documents
)

print("Total nodes extracted:", total_nodes)
print("Total relationships extracted:", total_relationships)

# ==========================================
# STEP 12: BUILD NETWORKX KNOWLEDGE GRAPH
# ==========================================

G = nx.DiGraph()

# Add all nodes and relationships to the graph
for graph_doc in graph_documents:

    # Add nodes
    for node in graph_doc.nodes:
        G.add_node(
            node.id,
            type=node.type
        )

    # Add relationships
    for relationship in graph_doc.relationships:
        G.add_edge(
            relationship.source.id,
            relationship.target.id,
            relation=relationship.type
        )

print("\nNetworkX Knowledge Graph created successfully!")

print("Total graph nodes:", G.number_of_nodes())
print("Total graph edges:", G.number_of_edges())

# ==========================================
# STEP 13: SAVE KNOWLEDGE GRAPH
# ==========================================

graph_file = BASE_DIR / "knowledge_graph" / "tnau_schemes_graph.graphml"

nx.write_graphml(G, graph_file)

print("\nKnowledge Graph saved successfully!")
print("Saved file:", graph_file)

# ==========================================
# STEP 14: LOAD SAVED KNOWLEDGE GRAPH
# ==========================================

loaded_graph = nx.read_graphml(graph_file)

print("\nSaved Knowledge Graph loaded successfully!")

print("Loaded nodes:", loaded_graph.number_of_nodes())
print("Loaded edges:", loaded_graph.number_of_edges())

# ==========================================
# STEP 15: FIND RELEVANT GRAPH NODES
# ==========================================

def find_relevant_nodes(question, graph):

    # Convert question into lowercase words
    question_words = question.lower().split()

    relevant_nodes = []

    # Check every node in the graph
    for node in graph.nodes:

        # Convert node name into lowercase
        node_name = node.lower()

        # Check whether any question word matches the node name
        for word in question_words:

            if word in node_name and len(word) > 3:

                relevant_nodes.append(node)

                break

    return relevant_nodes


# Test node retrieval

test_question = "What subsidies are available for paddy farmers?"

matched_nodes = find_relevant_nodes(test_question, loaded_graph)

print("\nRelevant Knowledge Graph Nodes:")

for node in matched_nodes:
    print("-", node)

# ==========================================
# STEP 16: RETRIEVE CONNECTED RELATIONSHIPS
# ==========================================

def get_related_information(matched_nodes, graph):

    related_information = []

    # Check each matched node
    for node in matched_nodes:

        # Get relationships connected to this node
        for source, target, data in graph.edges(node, data=True):

            relationship = data.get("relation", "RELATED_TO")

            information = (
                f"{source} --{relationship}--> {target}"
            )

            related_information.append(information)

    return related_information


# Test relationship retrieval

related_facts = get_related_information(
    matched_nodes,
    loaded_graph
)

print("\nKnowledge Graph Relationships:")

for fact in related_facts:
    print("-", fact)

# ==========================================
# STEP 17: PREPARE KNOWLEDGE GRAPH CONTEXT
# ==========================================

kg_context = "\n".join(related_facts)

print("\nKnowledge Graph Context:")
print(kg_context)

# ==========================================
# STEP 18: GENERATE ANSWER USING KNOWLEDGE GRAPH
# ==========================================

def generate_kg_answer(question, kg_context):

    prompt = f"""
    You are an agricultural scheme assistant.

    Answer the user's question using only the
    Knowledge Graph information provided below.

    If the information is insufficient, clearly
    mention that the answer could not be found
    in the Knowledge Graph.

    Knowledge Graph Information:
    {kg_context}

    User Question:
    {question}

    Provide a clear and helpful answer.
    """

    response = llm.invoke(prompt)

    return response.content


# Test Knowledge Graph answer generation

kg_answer = generate_kg_answer(
    test_question,
    kg_context
)

print("\n========== KNOWLEDGE GRAPH ANSWER ==========\n")
print(kg_answer)

# ==========================================
# STEP 19: GENERATE HYBRID RAG ANSWER
# ==========================================

def generate_hybrid_answer(question, retrieved_docs, kg_context):

    # Combine document chunks
    rag_context = "\n\n".join(
        doc.page_content for doc in retrieved_docs
    )

    # Prepare the combined prompt
    prompt = f"""
    You are an agricultural scheme assistant.

    Answer the user's question using both sources
    provided below.

    Source 1 - Traditional RAG Documents:
    {rag_context}

    Source 2 - Knowledge Graph:
    {kg_context}

    User Question:
    {question}

    Instructions:
    - Use information from both sources where relevant.
    - Do not invent information.
    - If information is unavailable, clearly mention it.
    - Answer in the same language as the user's question.
    - Provide a clear and helpful answer.
    """

    response = llm.invoke(prompt)

    return response.content


# Test Hybrid RAG

hybrid_answer = generate_hybrid_answer(
    test_question,
    retrieved_docs,
    kg_context
)

print("\n========== HYBRID RAG ANSWER ==========\n")
print(hybrid_answer)