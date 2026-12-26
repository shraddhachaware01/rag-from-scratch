# Python Notes

A list is a mutable ordered collection written with square brackets, so items can be added, removed, or changed after creation. A tuple is an immutable ordered collection written with parentheses, so its items cannot be changed once created. Tuples are often used for fixed records such as coordinates.

A dictionary stores key-value pairs and looks values up by key instead of by position. Dictionary keys must be hashable, which is why strings and numbers are common keys but lists cannot be keys. Looking up a missing key raises a KeyError unless the get method is used with a default value.

A decorator is a function that takes another function and returns a wrapped version of it, adding behaviour before or after the original call. Decorators are commonly used for logging, timing, caching, and checking permissions without changing the original function body.

A generator produces values lazily one at a time using the yield keyword instead of returning a whole list at once. Because values are produced on demand, generators use much less memory when working with large sequences. A list comprehension builds a list in one expression, for example squares of numbers from zero to nine.

The global interpreter lock, or GIL, allows only one thread to execute Python bytecode at a time in CPython. This means threads help with input and output bound work but do not speed up CPU bound work. Multiprocessing avoids the GIL by running separate processes, each with its own interpreter.

A virtual environment is an isolated folder containing its own Python interpreter and installed packages for one project. Using a virtual environment prevents package version conflicts between projects on the same machine. Exceptions are handled with try and except blocks so that expected errors, such as dividing by zero, do not crash the whole program.
