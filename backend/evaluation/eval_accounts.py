"""
One account per dataset: the app searches all of an account's documents, so two datasets in one
account would change each other's retrieval results.
"""
# dataset -> (account email, suffix of its variables in evaluation/.env)
ACCOUNTS = {
    "mini_wikipedia": ("eval-bench@example.com", ""),
    "bg": ("eval-bench-bg@example.com", "_BG"),
}

# Question sets that search another set's account and documents: hand-written questions about the same documents
SHARED_DOCUMENTS = {
    "bg_hard": "bg",
}
