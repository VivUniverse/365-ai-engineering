number = 99
num = 1.0

print(num)
while number >= 0:
    number -= 1
    num = num * 0.9
    print(num)


a = 1
b = 1
c = 1

for num in range(10):
    a *= 0.5
    b *= 0.9
    c *= 0.99

print(a, b, c)
