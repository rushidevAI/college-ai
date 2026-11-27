"""Generate sample college data for testing Phase 2."""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
base = os.path.join(ROOT, "data", "college")
os.makedirs(base, exist_ok=True)

# folders
paths = [
 "academics/BCA/sem3/DataStructures/notes",
 "academics/BCA/sem3/DataStructures/syllabus",
 "academics/BCA/sem3/DataStructures/slides",
 "exams/2026/sem3/question_papers",
 "notices/2026",
]
for p in paths:
    os.makedirs(os.path.join(base, p), exist_ok=True)

# notes txt
with open(os.path.join(base, "academics/BCA/sem3/DataStructures/notes/ds_notes.txt"), "w") as f:
    f.write("""Data Structures Notes - BCA Sem 3

Arrays: A collection of elements stored in contiguous memory locations.
Time complexity for access is O(1). Insertion and deletion are O(n).

Linked List: A linear data structure where elements are linked using pointers.
Singly linked list has nodes with data and next pointer.

Stack: LIFO structure. Operations: push, pop, peek. Used in recursion and expression evaluation.

Queue: FIFO structure. Operations: enqueue, dequeue. Used in BFS and scheduling.

Binary Search Tree: Each node has at most two children. Left child smaller, right child larger.
Search, insert, delete are O(log n) average.

Graph: Collection of vertices and edges. Traversal: BFS and DFS.
""")

# syllabus
with open(os.path.join(base, "academics/BCA/sem3/DataStructures/syllabus/syllabus.txt"), "w") as f:
    f.write("""Syllabus - Data Structures (BCA Sem 3)
Unit 1: Arrays and Strings
Unit 2: Linked Lists
Unit 3: Stacks and Queues
Unit 4: Trees and BST
Unit 5: Graphs and Hashing
Textbook: Data Structures Using C by Reema Thareja.
""")

# notice
with open(os.path.join(base, "notices/2026/exam_notice.txt"), "w") as f:
    f.write("""NOTICE: End semester examinations for BCA Sem 3 will be held from 10th December 2026.
Students must carry hall tickets. Reporting time 30 minutes before exam.
""")

# question paper
with open(os.path.join(base, "exams/2026/sem3/question_papers/ds_qp.txt"), "w") as f:
    f.write("""Question Paper - Data Structures BCA Sem 3 (2026)
Q1. Explain array vs linked list.
Q2. Implement stack using array.
Q3. What is BST? Give example.
Q4. BFS vs DFS.
""")

# slides pptx
try:
    from pptx import Presentation
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "Data Structures"
    slide.placeholders[1].text = "Arrays, Linked Lists, Stacks, Queues, Trees, Graphs"
    prs.save(os.path.join(base, "academics/BCA/sem3/DataStructures/slides/ds_slides.pptx"))
    print("pptx created")
except Exception as e:
    print("pptx err", e)

# pdf via reportlab
try:
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas
    pdf_path = os.path.join(base, "academics/BCA/sem3/DataStructures/notes/ds_handout.pdf")
    c = canvas.Canvas(pdf_path, pagesize=letter)
    c.drawString(100, 750, "Data Structures Handout")
    c.drawString(100, 730, "Binary Search Tree property: left < root < right.")
    c.drawString(100, 710, "Inorder traversal of BST gives sorted order.")
    c.save()
    print("pdf created")
except Exception as e:
    print("pdf err", e)

# docx
try:
    from docx import Document
    doc = Document()
    doc.add_heading("Attendance Policy", level=1)
    doc.add_paragraph("Minimum 75% attendance required to appear in exams.")
    doc.add_paragraph("Medical leave needs certificate within 3 days.")
    doc.save(os.path.join(base, "notices/2026/attendance_policy.docx"))
    print("docx created")
except Exception as e:
    print("docx err", e)

# DB
sys.path.insert(0, ROOT)
from database import init_db, get_conn
init_db()
conn = get_conn()
conn.execute("INSERT OR REPLACE INTO students VALUES (?,?,?, ?,?)", ("S001","Rahul Sharma","BCA","3","A"))
conn.execute("INSERT OR REPLACE INTO students VALUES (?,?,?, ?,?)", ("S002","Priya Verma","BCA","3","A"))
conn.execute("INSERT INTO marks (student_id,subject,exam_type,marks,max_marks,year) VALUES (?,?,?,?,?,?)",
             ("S001","Data Structures","midterm",42,50,"2026"))
conn.execute("INSERT INTO marks (student_id,subject,exam_type,marks,max_marks,year) VALUES (?,?,?,?,?,?)",
             ("S002","Data Structures","midterm",48,50,"2026"))
conn.execute("INSERT INTO attendance (student_id,subject,present,total,month,year) VALUES (?,?,?,?,?,?)",
             ("S001","Data Structures",18,24,"November","2026"))
conn.execute("INSERT INTO fees (student_id,year,amount_due,amount_paid,status) VALUES (?,?,?,?,?)",
             ("S001","2026",50000,30000,"partial"))
conn.commit()
conn.close()
print("DB seeded")
print("DONE")