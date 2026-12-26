# JavaScript Notes

A closure is a function that remembers variables from its outer scope even after the outer function has returned. Closures are useful for private state, function factories, and callbacks.

A Promise represents the eventual completion of an asynchronous operation. A Promise can be pending, fulfilled, or rejected. Async and await are syntax built on top of Promises that make asynchronous code easier to read.

The event loop lets JavaScript handle asynchronous tasks without blocking the main thread. Synchronous code runs first, then microtasks such as Promise callbacks, then macrotasks such as timers.

Hoisting moves declarations to the top of their scope. Function declarations are hoisted fully, while let and const are hoisted but stay in the temporal dead zone until their definition runs.

Variables declared with var are function scoped, while let and const are block scoped. A const binding cannot be reassigned after declaration, although the contents of a const object or array can still be mutated. Arrow functions do not have their own this binding and instead inherit this from the surrounding scope, which makes them useful inside callbacks.

Destructuring extracts values from arrays or properties from objects into separate variables in one statement. The spread operator copies the elements of an array or the properties of an object into a new array or object. Modules split code across files using export to share values and import to use values from another file.

Equality with double equals performs type coercion before comparing, so the string five equals the number five. Triple equals is strict equality and compares both value and type without coercion, which is why it is preferred. A callback is a function passed as an argument to another function so it can be called later, for example when an asynchronous operation finishes.

Every JavaScript object has a prototype, another object it inherits properties from through the prototype chain. When a property is not found on the object itself, the engine looks up the chain until it finds the property or reaches null. Classes are mostly syntax over this prototype system rather than a separate inheritance model.

The map method transforms each element of an array into a new array of the same length, while filter keeps only the elements that pass a test. The reduce method folds an array down to a single accumulated value, such as a total. None of map, filter, or reduce mutate the original array, which makes them predictable to reason about.

The fetch function sends an HTTP request and returns a Promise that resolves to a response object. A fetch Promise only rejects on network failure, so code must check the response status itself before trusting the body. Parsing a JSON body with the json method is also asynchronous and returns another Promise.

Optional chaining with the question mark and dot operator stops evaluation and returns undefined when the value before it is null or undefined, instead of throwing an error. The nullish coalescing operator supplies a fallback only for null or undefined, unlike logical OR which also treats zero and empty string as missing. Together they make reading nested data from an API safer.

JavaScript numbers are all double precision floating point values, so decimal arithmetic such as 0.1 plus 0.2 does not equal exactly 0.3. Money should therefore be handled in integer minor units such as paise or cents rather than floating point rupees or dollars. The Number type also has special values such as NaN, which is not equal to itself.

A setTimeout callback runs after at least the given delay, never exactly on time, because it must wait for the call stack to empty and for earlier queued tasks. Long synchronous work therefore delays timers and makes a page feel frozen. Breaking heavy work into smaller pieces lets the browser repaint between pieces.

JSON is a text format for data built from objects, arrays, strings, numbers, booleans, and null. JSON.stringify converts a JavaScript value into JSON text, and JSON.parse converts JSON text back into a value. Functions and undefined values are dropped when an object is stringified.
