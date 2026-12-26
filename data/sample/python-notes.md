# Python Notes

A list is a mutable ordered collection written with square brackets, so items can be added, removed, or changed after creation. A tuple is an immutable ordered collection written with parentheses, so its items cannot be changed once created. Tuples are often used for fixed records such as coordinates.

A dictionary stores key-value pairs and looks values up by key instead of by position. Dictionary keys must be hashable, which is why strings and numbers are common keys but lists cannot be keys. Looking up a missing key raises a KeyError unless the get method is used with a default value.

A decorator is a function that takes another function and returns a wrapped version of it, adding behaviour before or after the original call. Decorators are commonly used for logging, timing, caching, and checking permissions without changing the original function body.

A generator produces values lazily one at a time using the yield keyword instead of returning a whole list at once. Because values are produced on demand, generators use much less memory when working with large sequences. A list comprehension builds a list in one expression, for example squares of numbers from zero to nine.

The global interpreter lock, or GIL, allows only one thread to execute Python bytecode at a time in CPython. This means threads help with input and output bound work but do not speed up CPU bound work. Multiprocessing avoids the GIL by running separate processes, each with its own interpreter.

A virtual environment is an isolated folder containing its own Python interpreter and installed packages for one project. Using a virtual environment prevents package version conflicts between projects on the same machine. Exceptions are handled with try and except blocks so that expected errors, such as dividing by zero, do not crash the whole program.

A set stores unique items with no guaranteed order and supports fast membership tests, so checking whether a value is in a set is usually quicker than scanning a list. Sets also support union, intersection, and difference operations borrowed from mathematics. Because set items must be hashable, a set cannot contain a list.

Slicing extracts part of a sequence using start, stop, and step indexes, and the stop index is excluded from the result. A negative step reverses a sequence, so slicing a string with step minus one returns it backwards. Slicing a list returns a new list rather than modifying the original.

A context manager used with the with statement guarantees cleanup code runs even when an error occurs inside the block. Opening a file with with closes the file automatically at the end of the block, so the programmer cannot forget to close it. Database connections and locks are other common context managers.

Functions can accept extra positional arguments through star args and extra keyword arguments through double star kwargs. This lets a wrapper function forward arguments it does not need to name individually. Default argument values are evaluated once when the function is defined, so a mutable default such as an empty list is shared between calls and is a classic bug.

Python classes group data and behaviour together, and the init method initialises a new instance when it is created. Inheritance lets a subclass reuse and override methods from a parent class, and the super function calls the parent version of a method. Duck typing means code cares about what an object can do, such as having a read method, rather than its exact class.

Type hints annotate the expected types of arguments and return values, for example marking a parameter as an integer. Type hints do not change runtime behaviour by themselves, but tools such as mypy can check them before the program runs and catch mismatched calls early. Hints also serve as documentation for other readers.

The pip tool installs packages from an index into the active environment, and a requirements file lists the packages and versions a project depends on. Pinning exact versions in the requirements file makes installs reproducible on another machine. An f-string embeds expressions directly inside a string literal, which is usually clearer than joining pieces with plus signs.
