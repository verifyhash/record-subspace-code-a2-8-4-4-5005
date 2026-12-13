// Independent Magma verifier for the (8, 5005, 4; 4)_2 constant-dimension subspace code.
// Run: magma verify_magma.m

F := GF(2);
V := VectorSpace(F, 8);

lines := Split(Read("codes/a2_8_4_4_5005.txt"), "\n");
C := [];
for raw in lines do
    s := Trim(raw);
    if #s eq 0 or s[1] eq "#" then
        continue;
    end if;
    toks := Split(s, " ");
    assert #toks eq 4;
    rows := [ V ! [ StringToInteger(tok[i]) : i in [1..8] ] : tok in toks ];
    U := sub< V | rows >;
    assert Dimension(U) eq 4;
    Append(~C, U);
end for;

assert #C eq 5005;
assert #Set(C) eq 5005;

// Exact Grassmannian 3-subspace packing certificate:
// Two 4-subspaces U != W have dim(U meet W) <= 2 (subspace distance >= 4) iff they share no 3-subspace.
planes := {@ @};
for U in C do
    subs3 := Subspaces(U, 3);
    assert #subs3 eq 15;
    for P in subs3 do
        assert P notin planes;
        Include(~planes, P);
    end for;
end for;
assert #planes eq 5005 * 15;

// Verify exact orthogonal complement C^perp
Cperp := [ Dual(U) : U in C ];
assert #Set(Cperp) eq 5005;
for U in Cperp do
    assert Dimension(U) eq 4;
end for;

printf "MAGMA PASS: Verified A_2(8, 4; 4) >= %o (all %o 3-subspaces pairwise distinct, d_S >= 4).\n", #C, #planes;
quit;
