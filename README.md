# AI Study Companion

One app, two roles:

**Student**: ask questions from textbooks (with page references), take adaptive mock tests, submit answers to staff questions and see feedback, track weak topics.

**Staff**: upload PDFs, create questions with rubrics, run AI grading, review/override marks, see class-wide weak topics.

## Run
```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY="your-key"      # Windows: set ANTHROPIC_API_KEY=your-key
export STAFF_CODE="choose-a-secret"      # needed to register as staff
streamlit run app.py
```

Optional: `export CLAUDE_MODEL="claude-sonnet-5-5"` to change the model.
Data is stored in `study.db` (SQLite) next to the app.
