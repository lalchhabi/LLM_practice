from typing import TypedDict

class Employee (TypedDict):
    name = 'str'
    age = int
    weight = float
    department = str


first_employee: Employee = {"name":"Chhabi", 'age': '28', 'weight':81.2, 'department': 'AI'}

print(first_employee)