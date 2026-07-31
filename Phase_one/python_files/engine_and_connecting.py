from sqlalchemy import create_engine
from models import Base, Student

engine = create_engine("postgresql://postgres:mypassword@localhost:5432/mydatabase")
Base.metadata.create_all(engine)
