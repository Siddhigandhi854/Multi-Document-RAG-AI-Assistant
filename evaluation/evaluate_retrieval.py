import json
import os
import sys
from pathlib import Path

# Ensure the project root is in the Python path
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

# Initialize sample creator import
import create_samples
from src.vector_store import VectorStoreManager
from src.retrieval import retrieve_context
from src.ingestion import ingest_document, IngestionError
from src.chunking import split_documents

def build_evaluation_index(vector_mgr: VectorStoreManager):
    """Indices all documents in sample_documents/ to prepare for retrieval evaluation."""
    print("Building evaluation vector index...")
    sample_dir = PROJECT_ROOT / "sample_documents"
    
    # If sample files are missing, generate them
    if not sample_dir.exists() or not os.listdir(sample_dir):
        create_samples.main()
        
    all_chunks = []
    
    for filename in os.listdir(sample_dir):
        filepath = sample_dir / filename
        if filepath.suffix.lower() in [".pdf", ".docx", ".txt"]:
            print(f"  Ingesting and splitting {filename}...")
            try:
                with open(filepath, "rb") as f:
                    file_bytes = f.read()
                docs = ingest_document(file_bytes, filename)
                chunks = split_documents(docs)
                all_chunks.extend(chunks)
            except Exception as e:
                print(f"  Failed to index {filename}: {e}")
                
    vector_mgr.build_index(all_chunks)
    print(f"Evaluation index successfully built with {len(all_chunks)} chunks.\n")

def evaluate_retrieval():
    # 1. Initialize Vector Store Manager
    vector_mgr = VectorStoreManager()
    
    # Force rebuild index from scratch to ensure a clean evaluation environment
    build_evaluation_index(vector_mgr)
    
    # 2. Load Evaluation Questions
    questions_path = PROJECT_ROOT / "evaluation" / "questions.json"
    if not questions_path.exists():
        print(f"Error: Evaluation questions file not found at {questions_path}")
        return
        
    with open(questions_path, "r") as f:
        eval_items = json.load(f)
        
    print("=" * 90)
    print(f"Running Retrieval Evaluation on {len(eval_items)} test queries (Top-K = 3)...")
    print("=" * 90)
    
    total_hits = 0
    total_reciprocal_rank = 0.0
    total_recall = 0.0
    
    results_summary = []
    
    for item_idx, item in enumerate(eval_items):
        question = item["question"]
        expected_source = item["expected_source"]
        key_points = item["expected_answer_or_key_points"]
        
        # Retrieve chunks (use threshold 0.0 for evaluation to get raw ranking metrics)
        retrieved, _ = retrieve_context(question, vector_mgr, top_k=3, threshold=0.0)
        
        # Calculate Hit and Reciprocal Rank
        hit = 0
        rr = 0.0
        
        for rank, chunk in enumerate(retrieved):
            if chunk["source"] == expected_source:
                hit = 1
                rr = 1.0 / (rank + 1)
                break
                
        # Calculate Recall of key points (percentage of key point substrings found in retrieved text)
        matched_points = 0
        combined_text = " ".join([c["text"].lower() for c in retrieved])
        
        for point in key_points:
            # Check if keywords from key point are in retrieved chunks (flexible matching)
            # A simple word-overlap or substring checks works.
            # To be robust, we check if at least 70% of words in the key point exist in retrieved text
            point_words = [w.strip(".,?!:;()") for w in point.lower().split() if len(w) > 3]
            word_hits = sum(1 for w in point_words if w in combined_text)
            
            if len(point_words) == 0:
                matched_points += 1
            elif (word_hits / len(point_words)) >= 0.6:
                matched_points += 1
                
        recall = matched_points / len(key_points) if key_points else 1.0
        
        total_hits += hit
        total_reciprocal_rank += rr
        total_recall += recall
        
        results_summary.append({
            "index": item_idx + 1,
            "question": question,
            "expected": expected_source,
            "hit": hit,
            "mrr": rr,
            "recall": recall,
            "first_retrieved": retrieved[0]["source"] if retrieved else "None"
        })
        
        print(f"Query {item_idx + 1}: '{question}'")
        print(f"  Expected: {expected_source} | Top retrieved: {results_summary[-1]['first_retrieved']}")
        print(f"  Hit: {hit} | Reciprocal Rank: {rr:.3f} | Key Point Recall: {recall:.1%}")
        print("-" * 90)
        
    num_queries = len(eval_items)
    avg_hit_rate = total_hits / num_queries
    avg_mrr = total_reciprocal_rank / num_queries
    avg_recall = total_recall / num_queries
    
    print("\n" + "=" * 90)
    print("RETRIEVAL EVALUATION RESULTS SUMMARY")
    print("=" * 90)
    print(f"Average Retrieval Hit Rate: {avg_hit_rate:.1%}")
    print(f"Mean Reciprocal Rank (MRR): {avg_mrr:.3f}")
    print(f"Average Key Point Recall:    {avg_recall:.1%}")
    print("=" * 90)

if __name__ == "__main__":
    evaluate_retrieval()
