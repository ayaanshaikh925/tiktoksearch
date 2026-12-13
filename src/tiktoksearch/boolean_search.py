import re

# a token is "(", ")", a "quoted phrase", or any run of non-space, non-paren characters
TOKEN_PATTERN = re.compile(r'\(|\)|"[^"]*"|[^\s()]+')
OPERATORS = {"AND", "OR", "NOT"}  # uppercase only, so "and" is still a normal word

# tokenize the search query
# e.g. cat AND (dog OR horse) -> ["cat", "AND", "(", "dog", "OR", "horse", ")']
def tokenize(text):
    return TOKEN_PATTERN.findall(text)

# parse passed sql query into a tuple
# sql query cat AND (dog OR bird) will be in th form:
# ("AND", ("TERM","cat"), ("OR", ("TERM","dog"), ("TERM","bird")))

# precedence in the order of OR, AND, NOT, and TOKEN
# in terms of methods: parse_or, parse_and, parse_not, parse_atom
class Parser:
    def __init__(self, tokens):
        #stores the token list
        self.tokens = tokens
        # the pos of the nect token to be read
        self.pos = 0

    def peek(self):
        # if pos is within len(tokens), return the token at index pos
        if self.pos < len(self.tokens):
            return self.tokens[self.pos]
        # else return None. all other methods can use this to check if there are still tokens left to parse
        else:
            return None

    # return the token at index pos and increment the pos
    def take(self):
        tok = self.peek()
        self.pos += 1
        return tok

    # entry point for parsing
    def parse(self):
        # check for empty query
        if not self.tokens:
            raise ValueError("Empty query")
        # parse_or() will parse the entire search query
        node = self.parse_or()
        # if there is still a token after parsing the entire query, raise an error
        if self.peek() is not None:
            raise ValueError(f"Unexpected '{self.peek()}'")
        # return the parsed query
        return node

    # lowest precedence
    def parse_or(self):
        # parse left side of OR chunk first
        node = self.parse_and()
        # if there is an OR operator, skip past it and process the right side of OR chunk
        while self.peek() == "OR":
            self.take()
            # node is ("OR", left OR chunk, right OR chunk)
            node = ("OR", node, self.parse_and())
        # return either left OR chunk if no OR operator found or ("OR", left OR chunk, right OR chunk)
        return node

    def parse_and(self):
        #parse left side of AND chunk
        node = self.parse_not()
        while True:
            # check if there is an AND operator. if there is, skip over it and process right AND chunk.
            if self.peek() == "AND":
                self.take()
            # check this  and break if true:
            # right chunk exists, e.g. cat AND   <- no
            # next operator is OR, it needs to be processed by parse_or, which called this parse_and() method
            # if next
            elif self.peek() in (None, "OR", ")"):
                # nothing more to AND onto this node
                break
            # otherwise two terms are side by side: implicit AND
            # e.g cat dog parses into cat AND dog
            node = ("AND", node, self.parse_not())
        return node

    # highest precedence
    def parse_not(self):
        # check if next token is "NOT". if it is, remove "NOT" token and call parse_not with ("NOT, self.parse_not()) which will call parse_atom()
        # else call parse_atom()
        if self.peek() == "NOT":
            self.take()
            return ("NOT", self.parse_not())
        return self.parse_atom()

    # parse search term e.g. "cat"
    def parse_atom(self):
        tok = self.take()
        # check if token exists
        if tok is None:
            raise ValueError("Query ended unexpectedly")
        # if next token is open parenthesis, entire expression in the parenthesis must be processed, so parse_or() is called
        if tok == "(":
            node = self.parse_or()
            # check if closing parenthesis exists, raise ValueError if it doesn't
            if self.take() != ")":
                raise ValueError("Missing closing )")
            return node
        # check if two operators entered in a row or closing parenthesis was encountered before an open parenthesis
        # e.g. NOT NOT cat
        # e.g.  cat AND )dog OR horse)
        if tok in OPERATORS or tok == ")":
            raise ValueError(f"Unexpected '{tok}'")
        # mark current token as a term. remove double quotes from token
        return ("TERM", tok.strip('"'))

# process the parsed node from Parser.parse() into a valid sql query for DuckDB
def to_sql(node, make_leaf):
    # make leaf is the lambda function that generates the
    #Turn the tree into (sql, params). make_leaf(term) -> (sql, params)
    kind = node[0]
    # base case. only search term, so build its sql query and return
    if kind == "TERM":
        return make_leaf(node[1])
    # if node has a NOT operator, call to_sql on the right chunk of NOT
    if kind == "NOT":
        sql, params = to_sql(node[1], make_leaf)
        return f"(NOT {sql})", params

    # process left and right nodes into sql queries
    left_sql, left_params = to_sql(node[1], make_leaf)
    right_sql, right_params = to_sql(node[2], make_leaf)
    # params stay in left-to-right order, matching the ? placeholders
    return f"({left_sql} {kind} {right_sql})", left_params + right_params