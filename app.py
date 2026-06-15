import datetime
import json
from flask import Flask, render_template, request, redirect, url_for, session, flash, send_file, Response
from werkzeug.security import generate_password_hash, check_password_hash
from flask import Flask, render_template, jsonify 
from insightface.app import FaceAnalysis
import numpy as np
import pandas as pd
import base64
import os
import cv2

from io import BytesIO
from connection import conn


app = Flask(__name__)
app.secret_key = "your_secret_key"


# -------------------------
# ADMIN LOGIN
# -------------------------

ADMIN_USERNAME = "admin"
ADMIN_PASSWORD_HASH = generate_password_hash("admin123")
recognized_student = None

# -------------------------
# LOAD INSIGHTFACE MODEL
# -------------------------

face_app = FaceAnalysis(name="buffalo_l")
face_app.prepare(ctx_id=0, det_size=(640, 640))


# -------------------------
# LOAD KNOWN FACE ENCODINGS
# -------------------------

def load_known_faces():

    known_faces = []
    known_students = []

    results = conn.read("""
        SELECT students.id, students.name, students.enrollment_no, face_encodings.encoding
        FROM face_encodings
        JOIN students ON face_encodings.student_id = students.id
        WHERE students.approved = 1
    """)

    for row in results:

        encoding = base64.b64decode(row["encoding"])
        embedding = np.frombuffer(encoding, dtype=np.float32)

        if embedding.shape[0] == 512:

            known_faces.append(embedding)

            known_students.append({
                "id": row["id"],
                "name": row["name"],
                "enrollment": row["enrollment_no"]
            })

    return known_faces, known_students


known_faces, known_students = load_known_faces()

# -------------------------
# COSINE SIMILARITY
# -------------------------

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


# -------------------------
# MARK ATTENDANCE
# -------------------------

def mark_attendance(student_id):

    today = datetime.date.today().isoformat()
    current_time = datetime.datetime.now().strftime("%H:%M:%S")

    exists = conn.read(
        "SELECT * FROM attendance WHERE student_id=? AND date=?",
        (student_id, today)
    )

    if len(exists) == 0:

        conn.insert(
            "INSERT INTO attendance (student_id,date,time) VALUES (?,?,?)",
            (student_id, today, current_time)
        )

        print("Attendance inserted:", student_id)

        return True

    print("Attendance already exists:", student_id)

    return False

# -------------------------
# CAMERA STREAM FUNCTION
# -------------------------

def generate_frames():

    global recognized_student

    camera = cv2.VideoCapture(0)

    while True:

        success, frame = camera.read()

        if not success:
            break

        faces = face_app.get(frame)

        for face in faces:

            embedding = face.embedding

            best_score = 0
            best_match = None

            for db_embedding, student in zip(known_faces, known_students):

                score = cosine_similarity(embedding, db_embedding)

                if score > best_score:
                    best_score = score
                    best_match = student

            display_text = "Unknown"

            if best_score > 0.6 and best_match:

                student_id = best_match["id"]
                student_name = best_match["name"]
                enrollment = best_match["enrollment"]

                attendance_marked = mark_attendance(student_id)

                if attendance_marked:
                    status = "Attendance Taken"
                else:
                    status = "Already Marked"

                recognized_student = {
                    "name": student_name,
                    "enrollment": enrollment,
                    "status": status
                }

                display_text = f"{student_name} | {status}"

            bbox = [int(i) for i in face.bbox]

            cv2.rectangle(frame,(bbox[0],bbox[1]),(bbox[2],bbox[3]),(0,255,0),2)

            cv2.putText(
                frame,
                display_text,
                (bbox[0],bbox[1]-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0,255,0),
                2
            )

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


# -------------------------
# HOME PAGE
# -------------------------

@app.route("/")
def home():
    return render_template("home.html")

#------------------------
# RECOGNIZED STUDENT    
#------------------------

@app.route("/recognized_student")
def recognized_student_api():

    global recognized_student

    if recognized_student:
        data = recognized_student
        recognized_student = None
        return jsonify(data)

    return jsonify({})

# -------------------------
# ADMIN LOGIN
# -------------------------


@app.route("/admin_login", methods=["GET","POST"])
def admin_login():

    if request.method == "POST":

        username = request.form["username"]
        password = request.form["password"]

        if username == ADMIN_USERNAME and check_password_hash(ADMIN_PASSWORD_HASH,password):

            session["admin_logged_in"] = True
            return redirect(url_for("admin_dashboard"))

        flash("Invalid credentials")

    return render_template("admin_login.html")


# -------------------------
# ADMIN DASHBOARD
# -------------------------

@app.route("/admin_dashboard")
def admin_dashboard():

    if not session.get("admin_logged_in"):
        return redirect(url_for("admin_login"))

    return render_template("admin_dashboard.html")


# -------------------------
# ADMIN LOGOUT
# -------------------------

@app.route("/admin/logout")
def admin_logout():

    session.clear()
    return redirect(url_for("home"))


# -------------------------
# STUDENT REGISTRATION
# -------------------------

@app.route("/register_student", methods=["GET","POST"])
def register_student():

    if request.method == "POST":

        name = request.form["name"]
        mobile = request.form["mobile"]
        class_section = request.form["class_section"]
        year = request.form["year"]
        semester = request.form["semester"]
        dob = request.form["dob"]
        enrollment_no = request.form["enrollment_no"]

        photo = request.files["photo"]

        os.makedirs("static/faces", exist_ok=True)

        image_path = f"static/faces/{enrollment_no}.jpg"

        photo = request.files.get("photo")
        captured_image = request.form.get("captured_image")

        if photo and photo.filename != "":
            photo.save(image_path)

        elif captured_image:

            import base64

            image_data = captured_image.split(",")[1]
            image_bytes = base64.b64decode(image_data)

            with open(image_path, "wb") as f:
               f.write(image_bytes)

        else:
            flash("Please upload or capture a photo")
            return redirect(url_for("register_student"))

        

        student_id = conn.insert(
            """
            INSERT INTO students
            (name,mobile,class_section,year,semester,dob,enrollment_no,image_path)
            VALUES (?,?,?,?,?,?,?,?)
            """,
            (name,mobile,class_section,year,semester,dob,enrollment_no,image_path)
        )

        image = cv2.imread(image_path)

        faces = face_app.get(image)

        if faces:

            embedding = faces[0].embedding.astype(np.float32)
            encoded = base64.b64encode(embedding.tobytes()).decode("utf-8")

            conn.insert(
                "INSERT INTO face_encodings (student_id,encoding) VALUES (?,?)",
                (student_id,encoded)
            )

        flash("Registration submitted. Waiting for admin approval.")
        return redirect(url_for("home"))

    return render_template("register_student.html")


# -------------------------
# APPROVE STUDENTS
# -------------------------

@app.route("/approve_students")
def approve_students():

    if not session.get("admin_logged_in"):
        return redirect(url_for("admin_login"))

    students = conn.read("SELECT * FROM students WHERE approved = 0")

    return render_template("approve_students.html",students=students)


# -------------------------
# APPROVE SINGLE STUDENT
# -------------------------

@app.route("/approve_student/<int:student_id>")
def approve_student(student_id):

    if not session.get("admin_logged_in"):
        return redirect(url_for("admin_login"))

    conn.insert(
        "UPDATE students SET approved = 1 WHERE id = ?",
        (student_id,)
    )

    global known_faces, known_students
    known_faces, known_students = load_known_faces()
    flash("Student approved")

    return redirect(url_for("approve_students"))


# -------------------------
# STUDENT LIST
# -------------------------

@app.route("/student_list")
def student_list():

    if not session.get("admin_logged_in"):
        return redirect(url_for("admin_login"))

    students = conn.read("SELECT * FROM students WHERE approved = 1")

    return render_template("student_list.html",students=students)


# -------------------------
# DELETE STUDENT
# -------------------------

@app.route("/delete_student/<int:student_id>")
def delete_student(student_id):

    if not session.get("admin_logged_in"):
        return redirect(url_for("admin_login"))

    conn.insert("DELETE FROM students WHERE id = ?",(student_id,))

    flash("Student deleted")

    return redirect(url_for("approve_students"))


# -------------------------
# TAKE ATTENDANCE PAGE
# -------------------------

@app.route("/take_attendance")
def take_attendance():

    if not session.get("admin_logged_in"):
        return redirect(url_for("admin_login"))

    return render_template("take_attendance.html")


# -------------------------
# CAMERA STREAM
# -------------------------

@app.route("/video_feed")
def video_feed():

    return Response(
        generate_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


# -------------------------
# VIEW ATTENDANCE
# -------------------------

@app.route("/view_attendance")
def view_attendance():

    if not session.get("admin_logged_in"):
        return redirect(url_for("admin_login"))

    date = request.args.get("date")
    name = request.args.get("name","")

    query = """
        SELECT students.name, students.enrollment_no, attendance.date, attendance.time
        FROM attendance
        JOIN students ON attendance.student_id = students.id
        WHERE 1=1
    """

    params = []

    if date:
        query += " AND attendance.date=?"
        params.append(date)

    if name:
        query += " AND students.name LIKE ?"
        params.append("%"+name+"%")

    query += " ORDER BY attendance.date DESC"

    records = conn.read(query,tuple(params))

    return render_template(
        "view_attendance.html",
        attendance_records=records,
        date=date,
        name=name
    )


# -------------------------
# EXPORT ATTENDANCE
# -------------------------

@app.route("/export_attendance")
def export_attendance():

    if not session.get("admin_logged_in"):
        return redirect(url_for("admin_login"))

    query = """
        SELECT students.name, students.enrollment_no, attendance.date, attendance.time
        FROM attendance
        JOIN students ON attendance.student_id = students.id
    """

    data = conn.read(query)

    df = pd.DataFrame(data)

    output = BytesIO()

    with pd.ExcelWriter(output, engine="xlsxwriter") as writer:
        df.to_excel(writer,index=False)

    output.seek(0)

    return send_file(
        output,
        download_name="attendance.xlsx",
        as_attachment=True
    )


# -------------------------
# LOGOUT
# -------------------------

@app.route("/logout")
def logout():

    session.clear()
    return redirect(url_for("home"))



# -------------------------
# RUN SERVER
# -------------------------

if __name__ == "__main__":
    app.run(debug=True)