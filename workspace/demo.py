def greet(name):
    return f"Hello, {name}!"

class Person:
    def __init__(self, name, age):
        self.name = name
        self.age = age

    def introduce(self):
        return f"Hi, I'm {self.name} and I'm {self.age} years old."

# Variables
x = 10
y = 20

# Function call
print(greet("Ishu"))

# Class usage
p = Person("Ishu", 25)
print(p.introduce())

# Loop
for i in range(5):
    print(f"Iteration {i}")
