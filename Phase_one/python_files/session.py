from sqlalchemy.orm import Session
from models import Base, Student
from sqlalchemy import create_engine, select

engine = create_engine("postgresql://postgres:password@localhost:5432/mydatabase")
session = Session(engine)

new_student = Student(
    name="Hanna",
    age=25.0,
    is_enrolled=True,
    gpa=2.5,
    enrollment_date="2024-02-10",
    email="Hanna@test.com"
)

hanna = session.get(Student, "Hanna")
session.delete(hanna)
session.commit()
print(hanna.name)
