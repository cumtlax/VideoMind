<script setup lang="ts">
import type { VariableRow } from './trace'

defineProps<{ rows: VariableRow[] }>()
</script>

<template>
  <figure class="vars">
    <figcaption>变量变化</figcaption>
    <table>
      <thead>
        <tr>
          <th scope="col">变量</th>
          <th scope="col">执行前</th>
          <th scope="col">执行后</th>
        </tr>
      </thead>
      <tbody>
        <tr v-for="row in rows" :key="row.name" :class="{ changed: row.changed }">
          <th scope="row">{{ row.name }}</th>
          <td>{{ row.initial ? '初值' : row.before }}</td>
          <td><strong>{{ row.after }}</strong></td>
        </tr>
      </tbody>
    </table>
  </figure>
</template>

<style scoped>
.vars {
  margin: 0;
  min-width: 0;
}
figcaption {
  font-size: 12px;
  color: var(--viz-muted);
  margin-bottom: 4px;
}
table {
  width: 100%;
  border-collapse: collapse;
  font-size: 12px;
  background: var(--viz-content);
  border: 1px solid var(--viz-line);
  border-radius: 8px;
  overflow: hidden;
}
th,
td {
  text-align: left;
  padding: 4px 7px;
  border-bottom: 1px solid var(--viz-line);
  overflow-wrap: anywhere;
}
thead th {
  font-weight: 500;
  color: var(--viz-muted);
  background: var(--viz-bg);
}
tbody th {
  font-family: ui-monospace, monospace;
  font-weight: 600;
}
tbody tr:last-child th,
tbody tr:last-child td {
  border-bottom: 0;
}
tbody tr.changed td:last-child {
  background: #fef3c7;
}
tbody tr.changed td:last-child strong {
  color: #b45309;
}
</style>
