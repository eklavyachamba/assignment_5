#Name- Eklavya Chauhan
#Roll no- 2311067
from mylib import Cholesky, GaussSeidel, Jacobi

# Input and output files
input_file = "matrix1.txt"
output_file = "output1.txt"


chol = Cholesky(input_file)
# Check if the matrix is symmetric
n = len(chol.coeffs) 
choly = all(abs(chol.coeffs[i][j] - chol.coeffs[j][i]) < 1e-9 
            
        for i in range(n) for j in range(i+1, n))
# Solve using Cholesky if symmetric
if choly:
    chol_sol = chol.solve()
else:
    chol_sol = None
# Solve using Gauss-Seidel
gs = GaussSeidel(input_file, tol=1e-6)
gs_sol = gs.solve()

# Write results to output file
with open(output_file, "w") as f:
    if choly:
        f.write("Matrix check: Symmetric\n")
        f.write("Cholesky Decomposition Solution:\n")
        for idx, val in enumerate(chol_sol, start=1):
            f.write("  x{} = {:.6f}\n".format(idx, val))
        f.write("\n")
    else:
        f.write("Matrix check: Not symmetric\n")
        f.write("Cholesky method skipped.\n\n")

    f.write("Gauss-Seidel Iterative Solution:\n")
    for idx, val in enumerate(gs_sol, start=1):
        f.write("  x{} = {:.6f}\n".format(idx, val))

#Ques 2

# I have made the changes to make the matrix diagonally dominant within the Gauss-Siedel and Jacobi class itself in mylib.

infile = "matrix2.txt"     # input augmented matrix
outfile = "output2.txt"    # output file

with open(outfile, "w") as f:
    # === Jacobi ===
    f.write("=== Jacobi Method ===\n")
    jac = Jacobi(infile, tol=1e-6, max_iter=100)

    x_curr = [0.0] * jac.n
    f.write("Iteration Table (Jacobi Method)\n")
    header = "k\t" + "\t".join([f"x{i+1}" for i in range(jac.n)])
    f.write(header + "\n")
    f.write("0\t" + "\t".join(f"{val:.6f}" for val in x_curr) + "\n")

    for k in range(1, jac.max_iter + 1):
        x_next = jac.step(x_curr)
        f.write(f"{k}\t" + "\t".join(f"{val:.6f}" for val in x_next) + "\n")
        err = max(abs(x_next[i] - x_curr[i]) for i in range(jac.n))
        if err < jac.tol:
            f.write("\nApproximate solution: " + str([round(val, 6) for val in x_next]) + "\n")
            break
        x_curr = x_next

    f.write("\n" + "="*50 + "\n\n")

    # === Gauss-Seidel ===
    f.write("=== Gauss-Seidel Method ===\n")
    gs = GaussSeidel(infile, tol=1e-6, max_steps=100)

    x_curr = [0.0] * gs.n
    f.write("Iteration Table (Gauss-Seidel Method)\n")
    header = "k\t" + "\t".join([f"x{i+1}" for i in range(gs.n)])
    f.write(header + "\n")
    f.write("0\t" + "\t".join(f"{val:.6f}" for val in x_curr) + "\n")

    for k in range(1, gs.max_steps + 1):
        x_old = x_curr.copy()
        for i in range(gs.n):
            before = sum(gs.coeffs[i][j] * x_curr[j] for j in range(i))
            after  = sum(gs.coeffs[i][j] * x_old[j] for j in range(i+1, gs.n))
            x_curr[i] = (gs.rhs[i] - before - after) / gs.coeffs[i][i]

        f.write(f"{k}\t" + "\t".join(f"{val:.6f}" for val in x_curr) + "\n")

        err = max(abs(x_curr[j] - x_old[j]) for j in range(gs.n))
        if err < gs.tol:
            f.write("\nApproximate solution: " + str([round(val, 6) for val in x_curr]) + "\n")
            break

