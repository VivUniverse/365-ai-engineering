from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from sqlalchemy import CheckConstraint
from datetime import date
from sqlalchemy import ForeignKey

class Base(DeclarativeBase):
    pass

class Student(Base):
    __tablename__ = "students"
    name: Mapped[str] = mapped_column(nullable=False)
    id: Mapped[int] = mapped_column(primary_key=True)
    age: Mapped[float] = mapped_column()
    is_enrolled: Mapped[bool] = mapped_column()
    gpa: Mapped[float] = mapped_column()
    enrollment_date: Mapped[date] = mapped_column()
    email: Mapped[str] = mapped_column(unique=True)

    enrollments: Mapped[list["Enrollment"]] = relationship(back_populates="student")

    # Add Constraints to the table as a whole
    __table_args__ = (
        CheckConstraint("age > 0"),
    )

class Course(Base):
    __tablename__ = "courses"
    course_name: Mapped[str] = mapped_column(nullable=False)
    id: Mapped[int] = mapped_column(primary_key=True)

class Enrollment(Base):
    __tablename__ = "enrollments"
    id: Mapped[int] = mapped_column(primary_key=True)
    student_id: Mapped[int] = mapped_column(ForeignKey("students.id"))
    course_id: Mapped[int] = mapped_column(ForeignKey("courses.id"))
    student: Mapped["Student"] = relationship(back_populates="enrollments")
