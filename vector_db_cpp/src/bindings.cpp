#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "vector_index.h"

namespace py = pybind11;

PYBIND11_MODULE(vector_db, m) {
    m.doc() = "Custom C++ Vector Database with LSH using pybind11";

    py::class_<VectorDB>(m, "VectorDB")
        .def(py::init<int, int, int>(), 
             py::arg("dimension"), 
             py::arg("num_tables") = 5, 
             py::arg("num_hashes_per_table") = 8)
        .def("add_vector", &VectorDB::add_vector, "Add a vector with a string ID")
        .def("search", &VectorDB::search, "Search top_k nearest neighbors using LSH")
        .def("exact_search", &VectorDB::exact_search, "Search top_k nearest neighbors using Exact Match")
        .def("size", &VectorDB::size, "Get number of vectors in DB");
}
