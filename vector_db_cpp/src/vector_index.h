#pragma once

#include <vector>
#include <string>
#include <unordered_map>
#include <utility>
#include <random>

class VectorDB {
private:
    int dim;
    // Store original vectors: string ID -> float vector
    std::unordered_map<std::string, std::vector<float>> vectors;
    
    // LSH properties
    int num_tables;
    int num_hashes_per_table;
    
    // Random projection planes for LSH: [table_idx][hash_idx] -> normal vector
    std::vector<std::vector<std::vector<float>>> random_planes;
    
    // Hash tables for LSH: [table_idx] -> map(hash_val -> vector of IDs)
    std::vector<std::unordered_map<unsigned int, std::vector<std::string>>> hash_tables;

    // Helper: Compute cosine similarity
    float cosine_similarity(const std::vector<float>& A, const std::vector<float>& B) const;
    
    // Helper: Compute LSH hash for a vector
    unsigned int compute_hash(const std::vector<float>& vec, int table_idx) const;

public:
    VectorDB(int dimension, int num_tables = 5, int num_hashes_per_table = 8);
    
    // Add a vector to the database
    void add_vector(const std::string& id, const std::vector<float>& vec);
    
    // Search for top_k nearest neighbors using LSH (approximate)
    std::vector<std::pair<std::string, float>> search(const std::vector<float>& query, int top_k);
    
    // Exact search (baseline)
    std::vector<std::pair<std::string, float>> exact_search(const std::vector<float>& query, int top_k);

    // Get DB size
    int size() const;
};
