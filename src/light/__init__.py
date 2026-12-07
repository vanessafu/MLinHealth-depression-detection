"""Lightweight (<200M, no generative LLM) PHQ-8 severity estimation on cached text embeddings.

units.py   per-session text units (Q-A pairs, answers only, chunks, whole interview) + question ids
heads.py   pooling (mean / attention / question-id attention) and heads (items / total / GRM)
fit.py     training on cached embeddings, ridge / TF-IDF baselines, CV protocols and metrics
"""
