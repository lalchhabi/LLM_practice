from pydantic import BaseModel,EmailStr, Field
from typing import Optional


class Employee(BaseModel):
    name:str
    address:str
    age:Optional[int] = None
    email: EmailStr
    experience: int = Field(gt=1,lt=3, default=2, description="Must have more than one year experience in AI/LLM")


employee1 = Employee(**{'name':"Chhabi", 'address':'Chitwan','age':'30', 'email': 'tmg@gmail.com', 'experience':2})

result_dict = dict(employee1)

print(result_dict)