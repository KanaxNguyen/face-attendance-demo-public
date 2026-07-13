# Local model artifacts

This public repository does not include biometric data. Before running the app, add your own locally generated:

```text
student_database.pkl
optimal_threshold.pkl
```

`student_database.pkl` must contain a non-empty dictionary mapping identity labels to finite 512-dimensional FaceNet embeddings. `optimal_threshold.pkl` must contain a finite cosine-similarity threshold between 0 and 1.

Both `.pkl` files are ignored by Git. Do not publish artifacts derived from real people without informed consent and appropriate legal, security, access-control, and retention safeguards.
