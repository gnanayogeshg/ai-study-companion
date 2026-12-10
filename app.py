"""AI Study Companion - Streamlit app for students and staff."""
import hashlib, json, os, re, secrets, sqlite3
import anthropic
from pypdf import PdfReader
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")
STAFF_CODE = os.getenv("STAFF_CODE", "staff123")
DB_PATH = "study.db"

st.set_page_config(page_title="AI Study Companion", page_icon="🎓", layout="wide")

# ---------------------------------------------------------------- database
def db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    with db() as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS users(
            username TEXT PRIMARY KEY, pw TEXT, role TEXT);
        CREATE TABLE IF NOT EXISTS materials(
            id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, owner TEXT);
        CREATE TABLE IF NOT EXISTS pages(
            material_id INTEGER, page INTEGER, text TEXT);
        CREATE TABLE IF NOT EXISTS questions(
            id INTEGER PRIMARY KEY AUTOINCREMENT, material_id INTEGER,
            question TEXT, model_answer TEXT, rubric TEXT, max_marks REAL);
        CREATE TABLE IF NOT EXISTS submissions(
            id INTEGER PRIMARY KEY AUTOINCREMENT, question_id INTEGER,
            student TEXT, answer TEXT, ai_marks REAL, ai_feedback TEXT,
            final_marks REAL, status TEXT DEFAULT 'pending');
        CREATE TABLE IF NOT EXISTS quiz_results(
            student TEXT, material_id INTEGER, topic TEXT,
            correct INTEGER, total INTEGER, ts DEFAULT CURRENT_TIMESTAMP);
        """)

def hash_pw(password, salt=None):
    salt = salt or secrets.token_hex(8)
    h = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 100_000).hex()
    return f"{salt}${h}"

def check_pw(password, stored):
    salt, _ = stored.split("$")
    return hash_pw(password, salt) == stored

# --------------------------------------------------------------------- LLM
@st.cache_resource
def client():
    return anthropic.Anthropic()  # reads ANTHROPIC_API_KEY

def ask_llm(system, user, max_tokens=1500):
    resp = client().messages.create(
        model=MODEL, max_tokens=max_tokens, system=system,
        messages=[{"role": "user", "content": user}])
    return resp.content[0].text

def ask_json(system, user, max_tokens=3000):
    text = ask_llm(system + "\nReturn ONLY valid JSON, no markdown fences.", user, max_tokens)
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    return json.loads(text)

# --------------------------------------------------------- material / RAG
def ingest_pdf(file, owner):
    reader = PdfReader(file)
    with db() as c:
        mid = c.execute("INSERT INTO materials(name, owner) VALUES(?,?)",
                        (file.name, owner)).lastrowid
        for i, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                c.execute("INSERT INTO pages VALUES(?,?,?)", (mid, i, text))
    return mid

def get_materials():
    with db() as c:
        return c.execute("SELECT * FROM materials ORDER BY id DESC").fetchall()

def pick_material(label="Select study material", key="mat"):
    mats = get_materials()
    if not mats:
        st.info("No study material uploaded yet. Staff can upload PDFs.")
        return None
    names = {m["id"]: m["name"] for m in mats}
    return st.selectbox(label, list(names), format_func=lambda i: names[i], key=key)

def retrieve(material_id, query, k=4):
    with db() as c:
        rows = c.execute("SELECT page, text FROM pages WHERE material_id=?",
                         (material_id,)).fetchall()
    if not rows:
        return []
    texts = [r["text"] for r in rows]
    vec = TfidfVectorizer(stop_words="english").fit(texts + [query])
    sims = cosine_similarity(vec.transform([query]), vec.transform(texts))[0]
    top = sims.argsort()[::-1][:k]
    return [(rows[i]["page"], rows[i]["text"]) for i in top if sims[i] > 0]

def answer_question(material_id, question):
    chunks = retrieve(material_id, question)
    if not chunks:
        return "I couldn't find anything relevant in this material.", []
    context = "\n\n".join(f"[Page {p}]\n{t[:2500]}" for p, t in chunks)
    system = ("You are a helpful tutor. Answer ONLY using the provided pages. "
              "Cite pages like (Page 12). If the answer is not in the pages, say so. "
              "Keep the answer clear and student-friendly.")
    ans = ask_llm(system, f"Pages:\n{context}\n\nQuestion: {question}")
    return ans, chunks

# ------------------------------------------------------------------ grading
def grade_answer(q, student_answer):
    system = ("You are a fair teacher grading a short answer against a rubric. "
              "Award marks per criterion, never exceeding its max. Be consistent and kind in feedback.")
    user = f"""Question: {q['question']}
Model answer: {q['model_answer']}
Rubric: {q['rubric']}
Total marks: {q['max_marks']}
Student answer: {student_answer}

Return JSON: {{"criteria":[{{"name":"","awarded":0,"max":0,"reason":""}}],
"total":0,"feedback":"2-3 sentences with how to improve"}}"""
    result = ask_json(system, user)
    result["total"] = min(float(result["total"]), float(q["max_marks"]))
    return result

# ------------------------------------------------------------------- quiz
def weak_topics(student, material_id):
    with db() as c:
        rows = c.execute("""SELECT topic, SUM(correct) c, SUM(total) t FROM quiz_results
                            WHERE student=? AND material_id=? GROUP BY topic""",
                         (student, material_id)).fetchall()
    return sorted([(r["topic"], r["c"] / r["t"]) for r in rows if r["t"]], key=lambda x: x[1])

def generate_quiz(material_id, student, n, difficulty):
    weak = [t for t, acc in weak_topics(student, material_id) if acc < 0.6][:3]
    if weak:
        chunks = [c for t in weak for c in retrieve(material_id, t, k=2)]
        focus = f"Focus about 60% of questions on these weak topics: {', '.join(weak)}."
    else:
        with db() as c:
            rows = c.execute("SELECT page, text FROM pages WHERE material_id=? "
                             "ORDER BY RANDOM() LIMIT 4", (material_id,)).fetchall()
        chunks = [(r["page"], r["text"]) for r in rows]
        focus = "Cover a broad mix of topics."
    context = "\n\n".join(f"[Page {p}]\n{t[:2500]}" for p, t in chunks)
    system = "You write accurate multiple-choice exam questions strictly from the given material."
    user = f"""Material:\n{context}

Create {n} {difficulty} MCQs. {focus}
Return JSON list: [{{"question":"","options":["A","B","C","D"],"answer_index":0,
"topic":"short topic name","explanation":"why correct","page":0}}]"""
    return ask_json(system, user, max_tokens=4000)

# ------------------------------------------------------------------- auth
def auth_screen():
    st.title("🎓 AI Study Companion")
    login_tab, reg_tab = st.tabs(["Login", "Register"])
    with login_tab:
        u = st.text_input("Username", key="lu")
        p = st.text_input("Password", type="password", key="lp")
        if st.button("Login"):
            with db() as c:
                row = c.execute("SELECT * FROM users WHERE username=?", (u,)).fetchone()
            if row and check_pw(p, row["pw"]):
                st.session_state.user = {"name": row["username"], "role": row["role"]}
                st.rerun()
            else:
                st.error("Invalid username or password.")
    with reg_tab:
        u = st.text_input("Choose username", key="ru")
        p = st.text_input("Choose password", type="password", key="rp")
        role = st.radio("I am a", ["student", "staff"], horizontal=True)
        code = st.text_input("Staff code", type="password") if role == "staff" else ""
        if st.button("Create account"):
            if not u or not p:
                st.error("Username and password are required.")
            elif role == "staff" and code != STAFF_CODE:
                st.error("Wrong staff code.")
            else:
                try:
                    with db() as c:
                        c.execute("INSERT INTO users VALUES(?,?,?)", (u, hash_pw(p), role))
                    st.success("Account created. Please log in.")
                except sqlite3.IntegrityError:
                    st.error("Username already taken.")

# ---------------------------------------------------------------- student
def student_ask(user):
    st.subheader("📖 Ask your textbook")
    mid = pick_material(key="ask_mat")
    if not mid:
        return
    q = st.text_input("Your question")
    if st.button("Get answer") and q:
        with st.spinner("Searching the book..."):
            ans, chunks = answer_question(mid, q)
        st.markdown(ans)
        with st.expander("Source text"):
            for p, t in chunks:
                st.markdown(f"**Page {p}**")
                st.caption(t[:800])

def student_test(user):
    st.subheader("📝 Adaptive mock test")
    mid = pick_material(key="quiz_mat")
    if not mid:
        return
    weak = weak_topics(user["name"], mid)
    if weak:
        st.caption("Weak areas so far: " + ", ".join(f"{t} ({a:.0%})" for t, a in weak[:3]))
    c1, c2 = st.columns(2)
    n = c1.slider("Questions", 3, 15, 5)
    diff = c2.selectbox("Difficulty", ["easy", "medium", "hard"], index=1)
    if st.button("Generate test"):
        with st.spinner("Creating your test..."):
            try:
                st.session_state.quiz = generate_quiz(mid, user["name"], n, diff)
                st.session_state.quiz_mid = mid
                st.session_state.quiz_done = False
            except Exception as e:
                st.error(f"Could not generate the test: {e}")
    quiz = st.session_state.get("quiz")
    if not quiz:
        return
    answers = {}
    for i, item in enumerate(quiz):
        answers[i] = st.radio(f"Q{i+1}. {item['question']}", item["options"],
                              index=None, key=f"q{i}")
    if st.button("Submit test") and not st.session_state.get("quiz_done"):
        score, by_topic = 0, {}
        for i, item in enumerate(quiz):
            ok = answers[i] == item["options"][item["answer_index"]]
            score += ok
            t = by_topic.setdefault(item["topic"], [0, 0])
            t[0] += ok; t[1] += 1
        with db() as c:
            for topic, (cor, tot) in by_topic.items():
                c.execute("INSERT INTO quiz_results(student, material_id, topic, correct, total) "
                          "VALUES(?,?,?,?,?)", (user["name"], st.session_state.quiz_mid, topic, cor, tot))
        st.session_state.quiz_done = True
        st.success(f"Score: {score}/{len(quiz)}")
        for i, item in enumerate(quiz):
            right = item["options"][item["answer_index"]]
            icon = "✅" if answers[i] == right else "❌"
            st.markdown(f"{icon} **Q{i+1}** correct answer: {right}  \n"
                        f"_{item['explanation']}_ (Page {item.get('page', '?')})")

def student_assignments(user):
    st.subheader("✍️ Answer staff questions")
    with db() as c:
        qs = c.execute("SELECT * FROM questions ORDER BY id DESC").fetchall()
        done = {r["question_id"]: r for r in c.execute(
            "SELECT * FROM submissions WHERE student=?", (user["name"],))}
    if not qs:
        st.info("No questions posted yet.")
        return
    for q in qs:
        with st.expander(f"Q{q['id']}: {q['question'][:80]} ({q['max_marks']} marks)"):
            st.write(q["question"])
            sub = done.get(q["id"])
            if sub:
                st.write("**Your answer:**", sub["answer"])
                if sub["status"] == "approved":
                    st.success(f"Marks: {sub['final_marks']} / {q['max_marks']}")
                    st.write(sub["ai_feedback"])
                else:
                    st.info("Submitted. Waiting for staff review.")
            else:
                ans = st.text_area("Your answer", key=f"ans{q['id']}")
                if st.button("Submit", key=f"sub{q['id']}") and ans.strip():
                    with db() as c:
                        c.execute("INSERT INTO submissions(question_id, student, answer) "
                                  "VALUES(?,?,?)", (q["id"], user["name"], ans))
                    st.rerun()

def student_progress(user):
    st.subheader("📊 My progress")
    with db() as c:
        df = pd.read_sql_query("""SELECT topic, SUM(correct) correct, SUM(total) total
            FROM quiz_results WHERE student=? GROUP BY topic""", c, params=(user["name"],))
    if df.empty:
        st.info("Take a mock test to see your progress.")
        return
    df["accuracy %"] = (df["correct"] / df["total"] * 100).round(1)
    st.bar_chart(df.set_index("topic")["accuracy %"])
    st.dataframe(df.sort_values("accuracy %"), use_container_width=True)
    st.caption("Topics with low accuracy are used to build your next test.")

# ------------------------------------------------------------------ staff
def staff_materials(user):
    st.subheader("📚 Study material")
    f = st.file_uploader("Upload a PDF", type="pdf")
    if f and st.button("Process PDF"):
        with st.spinner("Reading pages..."):
            ingest_pdf(f, user["name"])
        st.success("Uploaded.")
    for m in get_materials():
        st.write(f"• {m['name']} (by {m['owner']})")

def staff_questions(user):
    st.subheader("❓ Create a question with rubric")
    mid = pick_material(key="q_mat")
    with st.form("newq"):
        q = st.text_area("Question")
        model = st.text_area("Model answer")
        rubric = st.text_area("Rubric (e.g. Definition - 2 marks; Example - 1 mark)")
        marks = st.number_input("Total marks", 1.0, 100.0, 5.0)
        if st.form_submit_button("Post question") and q and rubric:
            with db() as c:
                c.execute("INSERT INTO questions(material_id, question, model_answer, rubric, max_marks) "
                          "VALUES(?,?,?,?,?)", (mid, q, model, rubric, marks))
            st.success("Posted.")

def staff_grading(user):
    st.subheader("✅ Grade submissions")
    with db() as c:
        rows = c.execute("""SELECT s.*, q.question, q.model_answer, q.rubric, q.max_marks
            FROM submissions s JOIN questions q ON q.id = s.question_id
            ORDER BY s.status, s.id DESC""").fetchall()
    if not rows:
        st.info("No submissions yet.")
        return
    for r in rows:
        tag = "🟢" if r["status"] == "approved" else "🟡"
        with st.expander(f"{tag} {r['student']} - Q{r['question_id']}"):
            st.write("**Question:**", r["question"])
            st.write("**Answer:**", r["answer"])
            if st.button("Run AI grading", key=f"g{r['id']}"):
                with st.spinner("Grading..."):
                    try:
                        res = grade_answer(r, r["answer"])
                        with db() as c:
                            c.execute("UPDATE submissions SET ai_marks=?, ai_feedback=?, status='graded' "
                                      "WHERE id=?", (res["total"], res["feedback"], r["id"]))
                        st.session_state[f"crit{r['id']}"] = res["criteria"]
                        st.rerun()
                    except Exception as e:
                        st.error(f"Grading failed: {e}")
            for cr in st.session_state.get(f"crit{r['id']}", []):
                st.write(f"- {cr['name']}: {cr['awarded']}/{cr['max']} - {cr['reason']}")
            if r["ai_marks"] is not None:
                marks = st.number_input("Final marks", 0.0, float(r["max_marks"]),
                                        float(r["final_marks"] if r["final_marks"] is not None else r["ai_marks"]),
                                        key=f"m{r['id']}")
                fb = st.text_area("Feedback to student", r["ai_feedback"] or "", key=f"f{r['id']}")
                if st.button("Approve & release", key=f"a{r['id']}"):
                    with db() as c:
                        c.execute("UPDATE submissions SET final_marks=?, ai_feedback=?, status='approved' "
                                  "WHERE id=?", (marks, fb, r["id"]))
                    st.rerun()

def staff_reports(user):
    st.subheader("📈 Class report")
    with db() as c:
        topics = pd.read_sql_query("""SELECT topic, SUM(correct) correct, SUM(total) total
            FROM quiz_results GROUP BY topic""", c)
        marks = pd.read_sql_query("""SELECT student, ROUND(AVG(final_marks),2) avg_marks,
            COUNT(*) graded FROM submissions WHERE status='approved' GROUP BY student""", c)
    if topics.empty:
        st.info("No quiz data yet.")
    else:
        topics["accuracy %"] = (topics["correct"] / topics["total"] * 100).round(1)
        st.write("**Most-missed topics in the class**")
        st.dataframe(topics.sort_values("accuracy %"), use_container_width=True)
    if not marks.empty:
        st.write("**Student marks**")
        st.dataframe(marks, use_container_width=True)
        st.download_button("Download CSV", marks.to_csv(index=False), "marks.csv")

# ------------------------------------------------------------------- main
def main():
    init_db()
    if "user" not in st.session_state:
        auth_screen()
        return
    user = st.session_state.user
    st.sidebar.write(f"👤 **{user['name']}** ({user['role']})")
    if st.sidebar.button("Logout"):
        del st.session_state["user"]
        st.rerun()
    if not os.getenv("ANTHROPIC_API_KEY"):
        st.warning("Set ANTHROPIC_API_KEY to enable AI features.")

    if user["role"] == "student":
        pages = {"Ask textbook": student_ask, "Mock test": student_test,
                 "Staff questions": student_assignments, "My progress": student_progress}
    else:
        pages = {"Study material": staff_materials, "Create questions": staff_questions,
                 "Grade submissions": staff_grading, "Class report": staff_reports}
    choice = st.sidebar.radio("Menu", list(pages))
    pages[choice](user)

main()
