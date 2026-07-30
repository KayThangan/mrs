## LTL Syntax

This document explains the syntax of the parser used for recognizing and interpreting formulas in Linear Temporal Logic (LTL). 

The parser is implemented using a grammar defined in Lark, a Python parsing library. 

The grammar is specified using a context-free grammar format, and the Lark parser uses this to generate a parser capable of understanding LTL formulas.

### 1. Overview of LTL Grammar

The LTL grammar defined here handles several constructs common in Linear Temporal Logic:
- **Logical Formulas**: Including propositions, negations, and disjunctions.
- **Temporal Operators**: Specifically, the "next" (`X`) and "until" (`U`) operators.

### 2. Grammar Rules

	ltlformula: proposition | "(" ltlformula ")" | untilformula | nextformula | negltlformula | disjunctltlformula

This means that a LTL formula can be:
  - A proposition,
  - An untilformula (representing the "until" temporal operator),
  - A nextformula (representing the "next" temporal operator),
  - The negation of an LTL formula 
  - Or an LTL formula enclosed in brackets

	untilformula: "(" ltlformula "U" ltlformula ")"

An until formula is represented by two LTL formulas with a letter « U » separating them, and enclosed in parenthesis.

	nextformula: "X" "(" ltlformula ")"

A next LTL formula is represented using an « X » preceding a LTL formula, enclosed in parenthesis.

	disjunctltlformula: "(" ltlformula "|" ltlformula ")"

A disjunction of LTL formulas is represented by two ltlformula separated by the symbol « | » and enclised in parenthesis.

	negltlformula: "!" "(" ltlformula ")"

The negation of a LTL fomula is denoted by a ltlformula, enclosed in parenthesis, preceded by « ! ».

	proposition: /[a-z][0-9]*/

A basic proposition is represented by string that starts with a lowercase letter (`a-z`) and can be followed by any number of digits (`0-9`). This could represent variables like `p`, `q1`, or `x23`.

### 3. Additional Details

The parser will ignore any whitespace encountered during parsing.

### 4. Example LTL Formulas

Here are a few example formulas and how they would be parsed according to this grammar:

1. X (s1)
2. (s0 U s1)
3. !((s0 U s1))
4. !(((s0 | !(s0)) U !( ((s0 | !(s0)) U (s1 | s3)))))

