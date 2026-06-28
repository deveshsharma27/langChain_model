from pydantic import BaseModel,EmailStr, Field
from typing import Optional, ClassVar, Dict

class Student(BaseModel):

    name: str = 'devesh'
    age: Optional[int] = None
    email: EmailStr
    cgpa: float = Field(gt=0, lt=10, default=5, description='A decimal val is representing the cgpa of a student')

    new_student: ClassVar[Dict[str, object]] = {'age': 21, 'email': 'devesh@gmail.com'}


student = Student(**Student.new_student)

student_dict = student.model_dump()

print(student_dict['age'])