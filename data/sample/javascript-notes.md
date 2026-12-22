# JavaScript Notes

A closure is a function that remembers variables from its outer scope even after the outer function has returned. Closures are useful for private state, function factories, and callbacks.

A Promise represents the eventual completion of an asynchronous operation. A Promise can be pending, fulfilled, or rejected. Async and await are syntax built on top of Promises that make asynchronous code easier to read.

The event loop lets JavaScript handle asynchronous tasks without blocking the main thread. Synchronous code runs first, then microtasks such as Promise callbacks, then macrotasks such as timers.

Hoisting moves declarations to the top of their scope. Function declarations are hoisted fully, while let and const are hoisted but stay in the temporal dead zone until their definition runs.
