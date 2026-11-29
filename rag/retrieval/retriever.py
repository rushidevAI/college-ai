"""Retrieval with role and metadata filtering."""
from rag.vector_db import ChromaStore, allowed_roles


def build_where(user_role, user_id=None, extra=None):
    allowed = allowed_roles(user_role)
    where = {"access_role": {"$in": allowed}}
    clauses = [where]
    if extra:
        for k, v in extra.items():
            if v not in (None, ""):
                clauses.append({k: v})
    if user_role not in ("admin", "faculty") and user_id:
        # restrict student_records by student_id (handled per collection)
        pass
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def search(store, query, user_role="student", user_id=None, collections=None, n_per=4, extra_filters=None):
    if collections is None:
        collections = ["academics", "notices", "exams", "student_records", "admin", "external_wikipedia"]
    results = []
    for col in collections:
        if col == "student_records" and user_role not in ("admin", "faculty") and not user_id:
            continue  # no identity -> no student records
        where = build_where(user_role, user_id, extra_filters)
        if col == "student_records" and user_role not in ("admin", "faculty") and user_id:
            where = {"$and": [where, {"student_id": user_id}]}
        try:
            hits = store.query(col, query, n_results=n_per, where=where)
        except Exception:
            # Do not retry without filter - could leak data
            hits = []
        for h in hits:
            h["collection"] = col
            results.append(h)
    # sort by distance (lower better)
    results.sort(key=lambda x: (x.get("distance") is None, x.get("distance") or 0))
    return results[: n_per * len(collections)]