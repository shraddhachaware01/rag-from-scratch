# Databases Notes

A relational database stores data in tables made of rows and columns, where each row is one record and each column is one attribute of that record. A primary key uniquely identifies each row in a table, so no two rows can share the same primary key value. A foreign key in one table references the primary key of another table and links the two records together.

SQL is the language used to query and change relational data. A SELECT statement reads rows, a WHERE clause filters which rows are returned, and ORDER BY sorts the result. An INSERT adds new rows, an UPDATE changes existing rows, and a DELETE removes rows that match a condition.

A join combines rows from two tables based on a matching column, such as matching an order to the customer who placed it. An inner join returns only rows that match on both sides, while a left join keeps every row from the left table and fills missing right side values with null. Joining on an unindexed column over large tables can be very slow.

A database index is a separate data structure, often a balanced tree, that lets the database find rows by a column value without scanning the whole table. Indexes speed up reads that filter or sort on the indexed column, but they slow down writes because every insert must also update each index. Adding an index to every column is therefore not free.

A transaction groups several changes so that they either all succeed together or all roll back as if none happened. The ACID properties describe this promise: atomicity, consistency, isolation, and durability. Durability means a committed transaction survives a crash, while isolation means concurrent transactions do not see each other's half finished work.

Normalization organises tables to reduce duplicated data, so a fact such as a customer's city is stored in one place instead of being repeated on every order. Storing the same fact in many places risks update anomalies, where one copy changes and the others become stale. Sometimes teams deliberately denormalize and accept duplication to make frequent reads faster.

A unique constraint prevents duplicate values in a column, such as two accounts registering with the same email address. A not null constraint rejects rows where a required column is missing. Constraints are enforced by the database itself, so they hold even when application code has a bug.

An aggregate query summarises many rows into fewer values using functions such as COUNT, SUM, and AVG together with GROUP BY. A HAVING clause filters groups after aggregation, whereas WHERE filters individual rows before grouping. Confusing HAVING with WHERE is a common source of wrong reports.

Backups copy the database so it can be restored after accidental deletion, corruption, or hardware failure. A backup that has never been restored in a test is only a hope, not a recovery plan. Point in time recovery replays a transaction log to rebuild the database as it was at a chosen moment.
