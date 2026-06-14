#include "vector_index.h"
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <iostream>
#include <set>

VectorDB::VectorDB(int dimension, int num_tables, int num_hashes_per_table) 
    : dim(dimension), num_tables(num_tables), num_hashes_per_table(num_hashes_per_table) {
    
    std::mt19937 generator(42); // Fixed seed for reproducibility
    std::normal_distribution<float> distribution(0.0, 1.0);
    
    // Initialize random planes and hash tables
    random_planes.resize(num_tables);
    hash_tables.resize(num_tables);
    
    for (int t = 0; t < num_tables; ++t) {
        random_planes[t].resize(num_hashes_per_table);
        for (int h = 0; h < num_hashes_per_table; ++h) {
            std::vector<float> plane(dim);
            for (int i = 0; i < dim; ++i) {
                plane[i] = distribution(generator);
            }
            random_planes[t][h] = plane;
        }
    }
}

float VectorDB::cosine_similarity(const std::vector<float>& A, const std::vector<float>& B) const {
    if (A.size() != B.size() || A.empty()) return 0.0f;
    float dot_product = 0.0f;
    float norm_a = 0.0f;
    float norm_b = 0.0f;
    for (size_t i = 0; i < A.size(); ++i) {
        dot_product += A[i] * B[i];
        norm_a += A[i] * A[i];
        norm_b += B[i] * B[i];
    }
    if (norm_a == 0.0f || norm_b == 0.0f) return 0.0f;
    return dot_product / (std::sqrt(norm_a) * std::sqrt(norm_b));
}

unsigned int VectorDB::compute_hash(const std::vector<float>& vec, int table_idx) const {
    unsigned int hash_val = 0;
    for (int h = 0; h < num_hashes_per_table; ++h) {
        float dot_product = 0.0f;
        for (int i = 0; i < dim; ++i) {
            dot_product += vec[i] * random_planes[table_idx][h][i];
        }
        if (dot_product > 0) {
            hash_val |= (1 << h);
        }
    }
    return hash_val;
}

void VectorDB::add_vector(const std::string& id, const std::vector<float>& vec) {
    if (vec.size() != dim) {
        throw std::invalid_argument("Vector dimension does not match DB dimension");
    }
    
    vectors[id] = vec;
    
    // Add to all LSH hash tables
    for (int t = 0; t < num_tables; ++t) {
        unsigned int hash_val = compute_hash(vec, t);
        hash_tables[t][hash_val].push_back(id);
    }
}

std::vector<std::pair<std::string, float>> VectorDB::exact_search(const std::vector<float>& query, int top_k) {
    if (query.size() != dim) {
        throw std::invalid_argument("Query dimension does not match DB dimension");
    }
    
    std::vector<std::pair<std::string, float>> results;
    for (const auto& pair : vectors) {
        float sim = cosine_similarity(query, pair.second);
        results.push_back({pair.first, sim});
    }
    
    // Sort descending by similarity
    std::sort(results.begin(), results.end(), [](const auto& a, const auto& b) {
        return a.second > b.second;
    });
    
    if (results.size() > top_k) {
        results.resize(top_k);
    }
    
    return results;
}

std::vector<std::pair<std::string, float>> VectorDB::search(const std::vector<float>& query, int top_k) {
    if (query.size() != dim) {
        throw std::invalid_argument("Query dimension does not match DB dimension");
    }
    
    // Gather candidate IDs from all hash tables
    std::set<std::string> candidates;
    for (int t = 0; t < num_tables; ++t) {
        unsigned int hash_val = compute_hash(query, t);
        if (hash_tables[t].find(hash_val) != hash_tables[t].end()) {
            for (const auto& id : hash_tables[t][hash_val]) {
                candidates.insert(id);
            }
        }
    }
    
    // If not enough candidates found by LSH, fallback to exact search or just score what we have
    // Actually, scoring exact is fine since this is an approximate method and LSH is a filter.
    // However, if the dataset is tiny or LSH misses, we should probably just return the LSH results.
    // If we have fewer candidates than top_k, we might optionally want to search adjacent buckets.
    // For simplicity, we just score candidates. If empty, return exact.
    if (candidates.size() < top_k && vectors.size() < 1000) {
        // Fallback for small datasets
        return exact_search(query, top_k);
    }
    
    std::vector<std::pair<std::string, float>> results;
    for (const auto& id : candidates) {
        float sim = cosine_similarity(query, vectors[id]);
        results.push_back({id, sim});
    }
    
    std::sort(results.begin(), results.end(), [](const auto& a, const auto& b) {
        return a.second > b.second;
    });
    
    if (results.size() > top_k) {
        results.resize(top_k);
    }
    
    return results;
}

int VectorDB::size() const {
    return vectors.size();
}
