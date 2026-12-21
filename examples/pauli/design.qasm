OPENQASM 2.0;
include "qelib1.inc";
qreg q[2];
// Supplied input q0 first: 00
h q[0];
cx q[0],q[1];