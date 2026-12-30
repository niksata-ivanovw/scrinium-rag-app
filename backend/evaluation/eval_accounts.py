"""
One account per dataset: the app searches all of an account's documents, so two datasets in one
account would change each other's retrieval results.
"""
# dataset -> (account email, suffix of its variables in evaluation/.env)
ACCOUNTS = {
    "mini_wikipedia": ("eval-bench@example.com", ""),
    "bg": ("eval-bench-bg@example.com", "_BG"),
    "bg_scan": ("eval-bench-bg-scan@example.com", "_BG_SCAN"),
}

# Question sets about the documents of another set: they use its account and its eval_documents folder
SHARED_DOCUMENTS = {
    "bg_hard": "bg",
    "bg_multi": "bg",
}
