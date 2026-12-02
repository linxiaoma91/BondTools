import streamlit as st

st.title("Simple Addition Calculator")
st.write("Enter two numbers to calculate their sum.")

# Input fields for the two numbers
num1 = st.number_input("Enter the first number:", value=0.0, step=0.1, format="%.2f")
num2 = st.number_input("Enter the second number:", value=0.0, step=0.1, format="%.2f")

# Calculate the sum
total = num1 + num2

# Display the result
st.subheader("Result")
st.write(f"The sum of **{num1}** and **{num2}** is **{total}**")
