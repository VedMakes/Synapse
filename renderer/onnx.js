/*
 * Runs the small networks that SYNAPSE exports, without a library. Only the operators that
 * racing_event/onnx_artifact.py allows exist here. A model is data: nothing in the file is ever executed.
 */

const FLOAT = 1;
const DOUBLE = 11;
const ARRAYS = { [FLOAT]: Float32Array, [DOUBLE]: Float64Array };

const text = (bytes) => new TextDecoder().decode(bytes ?? new Uint8Array());
const view = (bytes) => new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);

/** Read a protobuf message into a function that returns all values of a field, by its number. */
function parse(bytes) {
  const fields = new Map();
  let at = 0;
  const varint = () => {
    let value = 0n;
    for (let shift = 0n; ; shift += 7n) {
      if (at >= bytes.length || shift > 63n) throw new Error('This is not an ONNX file');
      const byte = bytes[at++];
      value |= BigInt(byte & 127) << shift;
      if (byte < 128) return Number(BigInt.asIntN(64, value));
    }
  };
  const take = (length) => {
    if (length < 0 || at + length > bytes.length) throw new Error('This is not an ONNX file');
    at += length;
    return bytes.subarray(at - length, at);
  };
  const readers = { 0: varint, 1: () => take(8), 2: () => take(varint()), 5: () => take(4) };
  while (at < bytes.length) {
    const tag = varint();
    const field = Math.floor(tag / 8);
    const read = readers[tag % 8];
    if (!read) throw new Error('This is not an ONNX file');
    if (!fields.has(field)) fields.set(field, []);
    fields.get(field).push(read());
  }
  return (field) => fields.get(field) ?? [];
}

/** Return the integers of a repeated field, which may be packed together. */
const integers = (values) => values.flatMap((value) => {
  if (typeof value === 'number') return [value];
  // The packed form is a run of varints, so read it as fields by putting a tag before each.
  const tagged = [];
  let start = true;
  for (const byte of value) {
    if (start) tagged.push(8);
    tagged.push(byte);
    start = byte < 128;
  }
  return parse(Uint8Array.from(tagged))(1);
});

/** Everything is a table: a list is one row. */
function tensor(type, dims, data) {
  if (!ARRAYS[type]) throw new Error('This model uses numbers other than floats');
  if (dims.length > 2) throw new Error('This model uses tensors with more than two dimensions');
  const [rows, columns] = [1, 1, ...dims].slice(-2);
  if (data.length !== rows * columns) throw new Error('A weight table in this model is damaged');
  return { type, rows, columns, list: dims.length === 1, data };
}

function readTensor(bytes) {
  const field = parse(bytes);
  const [type] = field(2);
  const [size, get] = type === DOUBLE ? [8, 'getFloat64'] : [4, 'getFloat32'];
  const parts = field(9).length ? field(9) : field(type === DOUBLE ? 10 : 4);
  const data = parts.flatMap((part) => Array.from({ length: part.length / size }, (_, i) => view(part)[get](i * size, true)));
  return [text(field(8)[0]), tensor(type, integers(field(1)), (ARRAYS[type] ?? Array).from(data))];
}

function readNode(bytes) {
  const field = parse(bytes);
  const attributes = {};
  for (const raw of field(5)) {
    const attribute = parse(raw);
    const [float] = attribute(2);
    attributes[text(attribute(1)[0])] = float ? view(float).getFloat32(0, true) : attribute(3)[0] ?? 0;
  }
  return { inputs: field(1).map(text), output: text(field(2)[0]), operator: text(field(4)[0]), attributes };
}

function readShape(bytes) {
  const [type] = parse(bytes)(2);
  const [tensorType] = type ? parse(type)(1) : [];
  const [shape] = tensorType ? parse(tensorType)(2) : [];
  return shape ? parse(shape)(1).map((dimension) => parse(dimension)(1)[0]) : [];
}

const like = (source, rows, columns, value) => {
  const data = new ARRAYS[source.type](rows * columns);
  for (let row = 0; row < rows; row++) {
    for (let column = 0; column < columns; column++) data[row * columns + column] = value(row, column);
  }
  return { type: source.type, rows, columns, list: false, data };
};

/** Apply a function to numbers at the same place; a single row or column repeats. */
const together = (combine) => (_, ...tables) => {
  const rows = Math.max(...tables.map((table) => table.rows));
  const columns = Math.max(...tables.map((table) => table.columns));
  if (tables.some((table) => ![1, rows].includes(table.rows) || ![1, columns].includes(table.columns))) {
    throw new Error('The layers of this model do not fit together');
  }
  const pick = (table, row, column) => table.data[(table.rows === 1 ? 0 : row) * table.columns + (table.columns === 1 ? 0 : column)];
  return like(tables[0], rows, columns, (row, column) => tables.map((table) => pick(table, row, column)).reduce(combine));
};

const each = (change) => (_, table) => like(table, table.rows, table.columns, (row, column) => change(table.data[row * table.columns + column]));

const turned = (table) => like(table, table.columns, table.rows, (row, column) => table.data[column * table.columns + row]);

function multiply(a, b) {
  if (a.columns !== b.rows) throw new Error('The layers of this model do not fit together');
  return like(a, a.rows, b.columns, (row, column) => {
    let sum = 0;
    for (let i = 0; i < a.columns; i++) sum += a.data[row * a.columns + i] * b.data[i * b.columns + column];
    return sum;
  });
}

const add = together((a, b) => a + b);
const least = together((a, b) => Math.min(a, b));
const most = together((a, b) => Math.max(a, b));

const OPERATORS = {
  Add: add,
  Sub: together((a, b) => a - b),
  Mul: together((a, b) => a * b),
  Div: together((a, b) => a / b),
  Min: least,
  Max: most,
  Relu: each((x) => Math.max(0, x)),
  Elu: ({ alpha = 1 }, table) => each((x) => (x < 0 ? alpha * Math.expm1(x) : x))({}, table),
  Tanh: each(Math.tanh),
  Sigmoid: each((x) => 1 / (1 + Math.exp(-x))),
  Identity: each((x) => x),
  Cast: ({ to }, table) => ({ ...table, type: to, data: ARRAYS[to].from(table.data) }),
  Clip: (_, table, low, high) => {
    const raised = low ? most({}, table, low) : table;
    return high ? least({}, raised, high) : raised;
  },
  MatMul: (_, a, b) => multiply(a, b.list ? turned(b) : b),
  Gemm: ({ alpha = 1, beta = 1, transA = 0, transB = 0 }, a, b, c) => {
    const product = multiply(transA ? turned(a) : a, transB ? turned(b) : b);
    const scaled = alpha === 1 ? product : each((x) => alpha * x)({}, product);
    return c ? add({}, scaled, beta === 1 ? c : each((x) => beta * x)({}, c)) : scaled;
  },
};

/** Read an ONNX file and return a function from `inputs` numbers to `outputs` numbers. */
export function readModel(bytes, inputs, outputs) {
  const [graphBytes] = parse(bytes)(7);
  if (!graphBytes) throw new Error('This is not an ONNX file');
  const graph = parse(graphBytes);
  const constants = graph(5).map(readTensor);
  const nodes = graph(1).map(readNode);
  const unknown = nodes.find(({ operator }) => !Object.hasOwn(OPERATORS, operator));
  if (unknown) throw new Error(`This model uses ${unknown.operator}, which SYNAPSE does not support`);
  const [input, output] = [graph(11)[0], graph(12)[0]];
  if (!input || !output) throw new Error('This model has no input or output');
  const [inputName, outputName] = [input, output].map((value) => text(parse(value)(1)[0]));
  const size = readShape(input).at(-1);
  if (size !== inputs) throw new Error(`This model expects ${size} inputs, but the car has ${inputs}`);

  const run = (values) => {
    const tensors = new Map([...constants, [inputName, tensor(FLOAT, [1, inputs], Float32Array.from(values))]]);
    for (const { inputs: names, output: name, operator, attributes } of nodes) {
      const tables = names.map((key) => (key === '' ? undefined : tensors.get(key)));
      if (tables.some((table, i) => table === undefined && names[i] !== '')) throw new Error('A layer of this model has no input');
      tensors.set(name, OPERATORS[operator](attributes, ...tables));
    }
    return Array.from(tensors.get(outputName)?.data ?? []);
  };
  if (run(new Array(inputs).fill(0)).length !== outputs) throw new Error(`This model does not give ${outputs} outputs`);
  return run;
}
