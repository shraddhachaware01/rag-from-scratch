# JavaScript Notes

A closure is a function that remembers variables from its outer scope even after the outer function has returned. Closures are useful for private state, function factories, and callbacks.

A Promise represents the eventual completion of an asynchronous operation. A Promise can be pending, fulfilled, or rejected. Async and await are syntax built on top of Promises that make asynchronous code easier to read.

The event loop lets JavaScript handle asynchronous tasks without blocking the main thread. Synchronous code runs first, then microtasks such as Promise callbacks, then macrotasks such as timers.

Hoisting moves declarations to the top of their scope. Function declarations are hoisted fully, while let and const are hoisted but stay in the temporal dead zone until their definition runs.

Variables declared with var are function scoped, while let and const are block scoped. A const binding cannot be reassigned after declaration, although the contents of a const object or array can still be mutated. Arrow functions do not have their own this binding and instead inherit this from the surrounding scope, which makes them useful inside callbacks.

Destructuring extracts values from arrays or properties from objects into separate variables in one statement. The spread operator copies the elements of an array or the properties of an object into a new array or object. Modules split code across files using export to share values and import to use values from another file.

Equality with double equals performs type coercion before comparing, so the string five equals the number five. Triple equals is strict equality and compares both value and type without coercion, which is why it is preferred. A callback is a function passed as an argument to another function so it can be called later, for example when an asynchronous operation finishes.
