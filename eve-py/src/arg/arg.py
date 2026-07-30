# %%
import sys
import networkx as nx
from lark import Lark, Transformer
import itertools

# This code handles the reading of a text file from EVE
parser = Lark(r"""
    STRING: /([a-zA-Z_][a-zA-Z0-9_]*)/
    NUMBER: /(0|[1-9][0-9]*)/
    IGNORE: /.*\n/

    doc: IGNORE* states IGNORE* transitions IGNORE* lasso

    states: "######## Vertex List ########" state* "############################################################"
    state: "state: " NUMBER "| val: [" ["'" STRING "'" ("," "'"STRING"'")*] "]"

    transitions: "######## Transition Profile ########" transition* "############################################################"
    transition: NUMBER "--( [" actions? "] )-->" NUMBER

    actions: "'"STRING"'" (", '" STRING"'")*

    lasso: "LASSO: [" NUMBER ("," NUMBER)* "]"

    %import common.ESCAPED_STRING
    %import common.WS
    %ignore WS
    """, start="doc")


class EVETransformer(Transformer):
    def __init__(self):
        self.g = nx.DiGraph()
        self.t = []

    def doc(self, args):
        return (self.g, self.l, self.t)

    def state(self, args):
        v = []
        id = int(args[0])
        for i in args[1:]:
            v.append(str(i))

        self.g.add_node(id, val=v)
        # print("state args:",id,v)

    def transition(self, args):

        frm = int(args[0])
        to = int(args[-1])
        act = []
        if len(args) > 2:
            act = args[1]
        if (frm, to) not in self.g.edges:
            self.g.add_edge(frm, to, act=[act])
        else:
            new_act = self.g[frm][to]["act"]
            new_act.append(act)
            self.g[frm][to]["act"] = new_act
        self.t.append((frm, act, to))

    def actions(self, args):
        l = []
        for a in args:
            l.append(str(a))
        return l

    def lasso(self, args):
        self.l = []
        for i in args:
            self.l.append(int(i))


def parse_string(string):
    return EVETransformer().transform(parser.parse(string))


def parse_file(filename):
    with open(filename, 'r') as myfile:
        data = myfile.read()
        return parse_string(data)


# This class handles arguments as per the paper
# This class handles arguments as per the paper
class Argument():
    number_of_args = 0

    # This creates an initial argument
    # 1 - proposition
    # 2 - disjunction
    # 3 - next
    # 4 - until
    # 5 - negation
    def __init__(self, type_arg, conc, state, next=None, negation_of=None,
                 u_args=set(), left=None, right=None, subs=set()):
        self.subs = subs.union({self})
        self.state = state
        self.next = next
        self.conc = conc
        self.left = left
        self.negation_of = negation_of
        self.right = right
        self.u_args = u_args
        self.type_arg = type_arg
        self.id = Argument.number_of_args
        Argument.number_of_args += 1

    def __str__(self):
        if (self.type_arg == 1):
            return ("a" + str(self.id) + ": (" + str(self.state) + ", " + str(self.conc) + ")")
        elif (self.type_arg == 2):
            return ("a" + str(self.id) + ": (" + str(self.state) + ", a" + str(self.left.id) + ", a" + str(
                self.right.id) + ", " + str(self.conc) + ")")
        elif (self.type_arg == 3):
            return ("a" + str(self.id) + ": (" + str(self.state) + ", a" + str(self.next.id) + ", " + str(
                self.conc) + ")")
        elif (self.type_arg == 4):
            return ("a" + str(self.id) + ": (" + str(self.state) + ", [" + (
                ",".join(["a" + str(a.id) for a in self.u_args])) + "], a" + str(self.next.id) + ", " + str(
                self.conc) + ")")
        else:
            return ("a" + str(self.id) + ": (" + str(self.state) + ", a" + str(self.negation_of.id) + ", " + str(
                self.conc) + ")")

    def get_subs_str(self):
        return "[" + ",".join([str(a.id) for a in self.subs]) + "]"

    def evaluate(self, valuation_dic):
        if (self.type_arg == 1):
            if str(self.conc) in valuation_dic[self.state]:
                return valuation_dic[self.state][str(self.conc)]
            else:
                return False  # if it's a proposition that we never saw
        elif (self.type_arg == 2):
            return self.left.evaluate(valuation_dic) or self.right.evaluate(valuation_dic)
        elif (self.type_arg == 3):
            return self.next.evaluate(valuation_dic)
        elif (self.type_arg == 4):  # Until
            result = True
            for a in self.u_args:
                result = result and a.evaluate(valuation_dic)
            result = result and self.next.evaluate(valuation_dic)
            return result
        else:
            return not self.negation_of.evaluate(valuation_dic)

# %%
# This class formalises an LTL formula
# This class formalises an LTL formula
class LTL():
    def __str__(self):
        pass


class U(LTL):  # An until LTL formula
    def __init__(self, left, right):
        self.left = left
        self.right = right

    def __str__(self):
        return "(" + str(self.left) + ") U (" + str(self.right) + ")"


class X(LTL):  # A next LTL formula
    def __init__(self, formula):
        self.formula = formula

    def __str__(self):
        return "X(" + str(self.formula) + ")"


class N(LTL):
    def __init__(self, formula):
        self.formula = formula

    def __str__(self):
        return "!(" + str(self.formula) + ")"

    def __eq__(self, other):
        if isinstance(other, N):
            return self.formula == other.formula
        return False


class D(LTL):  # A disjunction LTL formula
    def __init__(self, left, right):
        self.left = left
        self.right = right

    def __eq__(self, other):
        if isinstance(other, D):
            return self.left == other.left and other.right == self.right
        return False

    def __str__(self):
        return "(" + str(self.left) + " ∨ " + str(self.right) + ")"


class P(LTL):  # A Proposition
    def __init__(self, proposition):
        self.proposition = proposition  # This is a string

    def __eq__(self, other):
        if isinstance(other, P):
            return self.proposition == other.proposition
        return False

    def __str__(self):
        return self.proposition

    def __hash__(self):
        return hash(self.proposition)

# This code allows to read a LTL formula given as text

ltl_grammar = r"""
    start: ltlformula

    ltlformula: proposition
            | "(" ltlformula ")"
            | untilformula
            | nextformula
            | negltlformula
            | disjunctltlformula

    untilformula: "(" ltlformula "U" ltlformula ")"

    nextformula: "X" "(" ltlformula ")"

    disjunctltlformula: "(" ltlformula "|" ltlformula ")"

    negltlformula: "!" "(" ltlformula ")"

    proposition: /[a-zA-Z][a-zA-Z0-9]*/

    %import common.WS
    %ignore WS
"""

ltl_parser = Lark(ltl_grammar, start='start', parser='lalr')


def parse_disjunct(tree):
    # We go down
    left = tree.children[0]
    right = tree.children[1]
    while left.data.value == "ltlformula":
        left = left.children[0]
    while right.data.value == "ltlformula":
        right = right.children[0]
    return D(parser_map[left.data.value](left), parser_map[right.data.value](right))


def parse_next(tree):
    tree = tree.children[0]  # We skip the next label
    while tree.data.value == "ltlformula":
        tree = tree.children[0]

    return X(parser_map[tree.data.value](tree))


def parse_negation(tree):
    tree = tree.children[0]  # We skip the negation label
    while tree.data.value == "ltlformula":
        tree = tree.children[0]
    return N(parser_map[tree.data.value](tree))


def parse_proposition(tree):
    return P(tree.children[0].value)


def parse_until(tree):
    # We go down
    left = tree.children[0]
    right = tree.children[1]
    while left.data.value == "ltlformula":
        left = left.children[0]
    while right.data.value == "ltlformula":
        right = right.children[0]

    return U(parser_map[left.data.value](left), parser_map[right.data.value](right))


parser_map = {
    "disjunctltlformula": parse_disjunct,
    "nextformula": parse_next,
    "untilformula": parse_until,
    "proposition": parse_proposition,
    "negltlformula": parse_negation
}


def parse_tree_to_LTL(tree):
    while ((tree.data.value == "start") or (tree.data.value == "ltlformula")):
        tree = tree.children[0]  # removing the start
    return parser_map[tree.data.value](tree)  # We give the tree with the actual label

def lasso_position_length_size(l):
    length = len(l) #Length of the loop+ tail
    last_state = l[length-1]
    lasso_loop = 0 #This is the position of the loop
    while(l[lasso_loop] != last_state):
        lasso_loop +=1
    return (lasso_loop,length, length - lasso_loop -1)

def next_state_lasso(l,i):
    lasso_loop, length, lasso_size = lasso_position_length_size(l)
    return i+1 if i+1 < length else (((i+1) - lasso_loop)%lasso_size)+lasso_loop

def current_state_lasso(l,i):
    lasso_loop, length, lasso_size = lasso_position_length_size(l)
    return i if i < length else (((i) - lasso_loop)%lasso_size)+lasso_loop


def backward_args_generation(LTL_formula, state, generated_args,
                             lasso):  # Note that state is the index of the state in the lasso
    # If the LTL formula is logical formula
    if (LTL_formula.__class__.__name__ == "P"):

        # We create the corresponding argument (if it has not been created before)
        exist_similar_arg = {a for a in generated_args if (a.type_arg == 1 and
                                                           a.conc == LTL_formula and
                                                           a.state == lasso[state])}
        if exist_similar_arg:
            return exist_similar_arg
        else:
            propositional_arg = Argument(1, LTL_formula, lasso[state])
            generated_args.add(propositional_arg)
            return {propositional_arg}

            # Disjunction
    elif (LTL_formula.__class__.__name__ == "D"):
        disjunct_args = set()
        left = backward_args_generation(LTL_formula.left, state, generated_args, lasso)
        right = backward_args_generation(LTL_formula.right, state, generated_args, lasso)

        for l in left:
            for r in right:
                exist_similar_arg = {a for a in generated_args if (a.type_arg == 2 and
                                                                   a.conc == LTL_formula and
                                                                   a.state == lasso[state] and
                                                                   a.left == l and
                                                                   a.right == r)}
                if exist_similar_arg:
                    for b in exist_similar_arg:
                        disjunct_args.add(b)
                else:
                    new_disjunct_arg = Argument(2, LTL_formula, lasso[state], left=l,
                                                right=r, subs=l.subs.union(r.subs))
                    disjunct_args.add(new_disjunct_arg)
                    generated_args.add(new_disjunct_arg)
        return disjunct_args


    # This returns the sets of arguments to accomodate next
    elif (LTL_formula.__class__.__name__ == "X"):
        next_state_args = backward_args_generation(LTL_formula.formula, next_state_lasso(lasso, state), generated_args,
                                                   lasso)
        next_args = set()
        for a in next_state_args:
            exist_similar_arg = {z for z in generated_args if (z.type_arg == 3 and
                                                               z.conc == LTL_formula and
                                                               z.state == lasso[state] and
                                                               z.next == a.id)}
            if exist_similar_arg:
                for b in exist_similar_arg:
                    next_args.add(b)
            else:
                next_args.add(Argument(3, LTL_formula, lasso[state], a, subs=a.subs))
        for a in next_args:
            generated_args.add(a)
        return next_args
    # This returns sets of arguments to accomodate the until
    elif (LTL_formula.__class__.__name__ == "U"):

        u_args = []
        until_args = set()
        _, _, lasso_size = lasso_position_length_size(lasso)
        for i in range(state, len(lasso) + lasso_size - 1):
            # The arguments that satisfy the left formula at step i
            args_satisfy_left_step_i = backward_args_generation(LTL_formula.left, current_state_lasso(lasso, i),
                                                                generated_args, lasso)
            # The arguments that satisfy the right formula at step i+1
            args_satisfy_right_next_step_i = backward_args_generation(LTL_formula.right, next_state_lasso(lasso, i),
                                                                      generated_args, lasso)

            # Now u_args is a set of sets
            u_args.append(args_satisfy_left_step_i)

            # We now get one argument for each step
            for p in itertools.product(*u_args):
                sets_of_until_arguments = set(p)

                # We calculate the subs of the left size
                left_subs = set().union(*[a.subs for a in sets_of_until_arguments])

                for a in {Argument(4, LTL_formula, lasso[state], b, u_args=sets_of_until_arguments.copy(),
                                   subs=left_subs.union(b.subs)) for b in args_satisfy_right_next_step_i}:
                    until_args.add(a)

        for a in until_args:
            generated_args.add(a)
        return until_args
    elif (LTL_formula.__class__.__name__ == "N"):
        neg_args = set()
        negation_of_args = backward_args_generation(LTL_formula.formula, state, generated_args, lasso)
        for a in negation_of_args:
            exist_similar_arg = {z for z in generated_args if (z.type_arg == 5 and
                                                               z.conc == LTL_formula and
                                                               z.state == lasso[state] and
                                                               z.negation_of == a)}
            if exist_similar_arg:
                for b in exist_similar_arg:
                    neg_args.add(b)
            else:
                new_neg_arg = Argument(5, LTL_formula, lasso[state], negation_of=a, subs=a.subs)
                neg_args.add(new_neg_arg)
                generated_args.add(new_neg_arg)

        return neg_args


class LTLArguments_backward():
    def __init__(self, g, l, user_formula):
        self.g = g;
        self.l = l;
        self.user_formula = user_formula
        positive_propositions = set()
        negative_propositions = set()

        for n in g.nodes:
            for p in g.nodes[n]['val']:
                positive_propositions.add(p)
                negative_propositions.add("!" + p)

        self.all_propositions = [positive_propositions, negative_propositions]
        self.backward_args = set()
        self.counter_example = set()
        self.evaluation_dics = {}  # This has an evaluation dictionary for each node
        self.backed_args = []  # We find the arguments that are backed
        self.attacks = set()

        # Creating evaluation dictionary for states
        for i in range(len(l) - 1):
            self.evaluation_dics[l[i]] = {}
            for p in positive_propositions:
                self.evaluation_dics[l[i]][p] = True if p in g.nodes[l[i]]['val'] else False

        # Creating the user arguments from the formula
        self.user_formula = parse_tree_to_LTL(ltl_parser.parse(user_formula))

        # We generate the arguments
        backward_args_generation(self.user_formula, 0, self.backward_args, l)

        # We generate the attacks
        self.generate_attacks()

        # We look at the generated backward arguments that are at the initial node and have the user formula as conclusion
        for x in {x for x in self.backward_args if (x.state == l[0] and x.conc == self.user_formula)}:
            if x.evaluate(self.evaluation_dics):  # We found a suitable argument
                if self.is_winning(x.id):
                    self.backed_args.append(x)

    def generate_attacks(self):
        union_args = {a for a in self.backward_args if a.type_arg == 4}  # We get union arguments
        for a in union_args:
            if a.evaluate(self.evaluation_dics) == True:
                for b in union_args:
                    if (b.evaluate(self.evaluation_dics) == False) and (b.state == a.state) and (b.conc == a.conc):
                        for z in self.backward_args:
                            if (b in z.subs):
                                self.attacks.add((a.id, z.id))

    def is_winning(self, id_of_arg):
        if id_of_arg not in {z for (w, z) in self.attacks}:  # The argument is not attacked
            return True
        else:
            this_is_winning = True
            attackers = {w for (w, z) in self.attacks if z == id_of_arg}
            for x in attackers:
                this_is_winning = this_is_winning and (not self.is_winning(x))
            return this_is_winning

    def show_user_formula(self):
        print("User Formula:")
        print(self.user_formula)

    def show_initial_arguments(self):
        print("Initial arguments:")
        for i in range(len(self.l) - 1):
            for a in {b for b in self.initial_args if b.state == self.l[i]}:
                print(a)

    def show_backward_arguments(self):
        print("Backward arguments:")
        for i in range(len(self.l) - 1):
            for a in {b for b in self.backward_args if b.state == self.l[i]}:
                print(a.evaluate(self.evaluation_dics), a, a.get_subs_str())

    def show_backed_arguments(self):
        print("Backed arguments:")
        for i in range(len(self.l) - 1):
            for a in {b for b in self.backed_args if b.state == self.l[i]}:
                print(a)

    def is_formula_inferred(self):
        return any(self.backed_args)

    def show_node_valuation(self):
        print("Nodes:")
        for n in {m for m in self.g.nodes if m in self.l}:
            print(n, self.g.nodes[n]['val'])

    def show_edges(self):
        print("Edges:")
        for e in self.g.edges:
            print(e, self.g.edges[e]['act'])

    def show_lasso(self):
        print("lasso:", self.l)

    def explanation_dialogue(self):
        print("---Explanation Dialogue---")

        if any(self.backed_args):
            print("Possible explanation arguments")
            argument_to_be_explained = None
            for i in range(len(self.backed_args)):
                print("Choice", i, "-", self.backed_args[i])
            index = -1
            while (index < 0 or index >= len(self.backed_args)):
                index = int(input("Select one explanation to be expanded."))

            continue_exploration = True
            while (continue_exploration):
                user_text = input("Enter the ID of the argument you want to expand. (E to exit) ")
                if user_text == "E":
                    continue_exploration = False
                elif (int(user_text) not in {a.id for a in self.backward_args}):
                    print("Incorrect argument ID")
                else:
                    print([(a.evaluate(self.evaluation_dics), str(a)) for a in self.backward_args if
                           a.id == int(user_text)][0])


        else:
            print("The formula is not inferred. For an explanation, please enter the negation of the formula")

'''add a function to be imported as a module'''


def dialog():
    (g, l, t) = parse_file("arg/eve.txt")

    ##We modify the node valuation to add actions
    for (fr, acts, to) in t:
        for act in acts:
            g.nodes[fr]['val'].append(act)

    ltl_formula = input("Input your LTL formula: ")

    # F = LTLArguments_backward(g,l,"[X[X[[s0,p,!s1]]]] U [X[[s0,p]]]")
    F = LTLArguments_backward(g, l, ltl_formula)

    F.show_user_formula()

    F.show_lasso()

    F.show_node_valuation()

    # F.show_initial_arguments()
    F.show_backward_arguments()
    F.is_formula_inferred()
    F.explanation_dialogue()

# %%