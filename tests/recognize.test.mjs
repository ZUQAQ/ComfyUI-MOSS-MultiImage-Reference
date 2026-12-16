// tests/recognize.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import { recognizeFeatures } from '../web/recognize.js';

const names = ['a', 'b', 'c'];
const fail = (errors) => ({ valid: [], errors });

test('全成功：首轮全部标记首次成功，不触发补识别', async () => {
  const calls = [];
  const res = await recognizeFeatures(names, async (list, isRetry) => {
    calls.push([list, isRetry]);
    return { valid: list, errors: {} };
  });
  assert.deepEqual({ ...res, states: { ...res.states } }, { stopped: false, states: { a: '首次成功', b: '首次成功', c: '首次成功' } });
  assert.deepEqual(calls, [[names, false]]);
});

test('空列表：直接返回，不调用 attempt 与 checkpoint', async () => {
  let called = 0;
  const res = await recognizeFeatures([], async () => { called++; return { valid: [], errors: {} }; }, {
    checkpoint: async () => { called++; return true; },
  });
  assert.deepEqual({ ...res, states: { ...res.states } }, { stopped: false, states: {} });
  assert.equal(called, 0);
});

test('两失败各单项按序重试一次', async () => {
  const calls = [];
  const res = await recognizeFeatures(names, async (list, isRetry) => {
    calls.push([list, isRetry]);
    if (!isRetry) return { valid: ['b'], errors: { a: '超时', c: '模糊' } };
    return { valid: list, errors: {} };
  });
  assert.deepEqual(calls, [[names, false], [['a'], true], [['c'], true]]);
  assert.deepEqual({ ...res.states }, { a: '补识别成功', b: '首次成功', c: '补识别成功' });
  assert.equal(res.stopped, false);
});

test('首轮抛错：全部记为待检查并继续补识别', async () => {
  const calls = [];
  const res = await recognizeFeatures(['a', 'b'], async (list, isRetry) => {
    calls.push([list, isRetry]);
    if (!isRetry) throw new Error('网络中断');
    return { valid: ['a'], errors: { b: '仍失败' } };
  });
  assert.deepEqual(calls, [[['a', 'b'], false], [['a'], true], [['b'], true]]);
  assert.deepEqual({ ...res.states }, { a: '补识别成功', b: '待检查 · 仍失败' });
  assert.equal(res.stopped, false);
});

test('补识别仍失败：保留失败原因，不重复重试', async () => {
  const calls = [];
  const res = await recognizeFeatures(['a'], async (list, isRetry) => {
    calls.push([list, isRetry]);
    return fail({ a: isRetry ? '二次失败' : '首次失败' });
  });
  assert.equal(calls.length, 2);
  assert.deepEqual({ ...res.states }, { a: '待检查 · 二次失败' });
});

test('暂停检查点：首轮前停止', async () => {
  let called = 0;
  const res = await recognizeFeatures(names, async () => { called++; return { valid: names, errors: {} }; }, {
    checkpoint: async () => false,
  });
  assert.deepEqual({ ...res, states: { ...res.states } }, { stopped: true, states: { a: '等待处理', b: '等待处理', c: '等待处理' } });
  assert.equal(called, 0);
});

test('暂停检查点：补识别中途停止，已处理项保留结果', async () => {
  let checks = 0;
  const res = await recognizeFeatures(['a', 'b'], async (list, isRetry) => {
    if (!isRetry) return fail({ a: 'x', b: 'y' });
    return { valid: list, errors: {} };
  }, { checkpoint: async () => ++checks <= 2 });
  assert.equal(res.stopped, true);
  assert.deepEqual({ ...res.states }, { a: '补识别成功', b: '待检查 · y' });
});

test('关闭 retry：失败项不补识别', async () => {
  const calls = [];
  const res = await recognizeFeatures(names, async (list, isRetry) => {
    calls.push([list, isRetry]);
    return { valid: ['a'], errors: { b: '超时' } };
  }, { retry: false });
  assert.deepEqual(calls, [[names, false]]);
  assert.deepEqual({ ...res.states }, { a: '首次成功', b: '待检查 · 超时', c: '待检查 · 未返回结果' });
});

