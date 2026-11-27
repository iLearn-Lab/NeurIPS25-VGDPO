import os
import json
import argparse

def merge_and_sort(args):
    all_answers = []
    
    # 1. Collect all chunk files
    for i in range(args.num_chunks):
        chunk_file = f"{args.answers_file}_{i}.jsonl"
        if not os.path.exists(chunk_file):
            print(f"Warning: Chunk file {chunk_file} does not exist!")
            continue
        with open(chunk_file, 'r') as f:
            for line in f:
                all_answers.append(json.loads(line))
                
    print(f"Total collected answers: {len(all_answers)}")

    # 2. **CRITICAL**: Sort by question_id to strictly match POPE's Ground Truth order
    all_answers.sort(key=lambda x: x["question_id"])

    # 3. Write out in POPE's official expected format (without question_id)
    with open(args.answers_file, 'w') as f:
        for ans in all_answers:
            f.write(json.dumps({
                "question": ans["question"], 
                "answer": ans["answer"]
            }) + "\n")
            
    print(f"Merged properly and saved to {args.answers_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--answers-file", type=str, required=True)
    parser.add_argument("--num-chunks", type=int, required=True)
    args = parser.parse_args()

    merge_and_sort(args)