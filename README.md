# Fuzzy Logic-Based Car Acceleration Controller

**University:** [Islamic Azad University of Rudehen]  
**Course:** [Soft Computing]  
**Project Type:** University Assignment  
**Author:** [Sina Majd]  

---

## Project Overview

This project implements a **fuzzy logic system** to determine the acceleration of a car based on its **current speed** and **distance to the car in front**. The system uses **Mamdani fuzzy inference** with both **MIN (clipping)** and **PROD (scaling)** implication methods, and calculates the final crisp acceleration using the **centroid defuzzification** method.  

### Key Features:
- Fuzzy membership functions for **speed**, **distance**, and **acceleration**.
- Fuzzy rule base combining speed and distance to infer acceleration.
- Mamdani inference with both **MIN** and **PROD** methods.
- Visualization of input and output membership functions.
- Top contributing rules printed for analysis.

---

## Fuzzy System Design

1. **Input Variables:**
   - **Speed (km/h):** low, medium, high
   - **Distance (m):** low, medium, high

2. **Output Variable:**
   - **Acceleration (m/s²):** very negative, negative, zero, positive, very positive

3. **Membership Functions:**
   - Triangular (`trimf`) and trapezoidal (`trapmf`) membership functions.

4. **Rule Base (Sample):**
   - IF distance is low AND speed is medium THEN acceleration is negative
   - IF distance is high AND speed is low THEN acceleration is very positive
   - *(9 rules in total combining all inputs)*

---

## Dependencies

This project requires **Python 3** and the following packages:

```bash
pip install numpy matplotlib
