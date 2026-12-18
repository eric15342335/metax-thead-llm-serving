import {
  type ColumnDef,
  flexRender,
  getCoreRowModel,
  getSortedRowModel,
  type SortingState,
  useReactTable,
} from "@tanstack/react-table";
import { ArrowDown, ArrowUp } from "lucide-react";
import { useState } from "react";
import { cn } from "../lib/cn";

export const TH = "whitespace-nowrap px-3 py-2 text-left font-medium text-muted";
export const TD = "px-3 py-2 align-middle";
export const NUM = "text-right tabular-nums";

const ARIA_SORT = { asc: "ascending", desc: "descending" } as const;

interface DataTableProps<Row> {
  label: string;
  columns: ColumnDef<Row>[];
  rows: Row[];
  /** Column ids that hold numbers: right aligned, tabular figures. */
  numeric: string[];
  empty: string;
}

export function DataTable<Row>({ label, columns, rows, numeric, empty }: DataTableProps<Row>) {
  const [sorting, setSorting] = useState<SortingState>([]);
  const table = useReactTable({
    data: rows,
    columns,
    state: { sorting },
    onSortingChange: setSorting,
    getCoreRowModel: getCoreRowModel(),
    getSortedRowModel: getSortedRowModel(),
  });
  const align = (id: string) => numeric.includes(id) && NUM;
  return (
    <div className="overflow-x-auto rounded-md border bg-surface">
      <table aria-label={label} className="w-full border-collapse">
        <thead>
          {table.getHeaderGroups().map((group) => (
            <tr key={group.id} className="border-b">
              {group.headers.map(({ id, column, getContext }) => {
                const sorted = column.getIsSorted();
                const Arrow = sorted === "desc" ? ArrowDown : ArrowUp;
                return (
                  <th
                    key={id}
                    scope="col"
                    aria-sort={sorted ? ARIA_SORT[sorted] : "none"}
                    className={cn(TH, align(id))}
                  >
                    <button
                      type="button"
                      className="inline-flex items-center gap-1 hover:text-ink"
                      onClick={column.getToggleSortingHandler()}
                    >
                      {flexRender(column.columnDef.header, getContext())}
                      {sorted && <Arrow aria-hidden="true" className="size-3" />}
                    </button>
                  </th>
                );
              })}
            </tr>
          ))}
        </thead>
        <tbody>
          {table.getRowModel().rows.map((row) => (
            <tr key={row.id} className="relative border-b last:border-0 hover:bg-subtle">
              {row.getVisibleCells().map((cell) => (
                <td key={cell.id} className={cn(TD, align(cell.column.id))}>
                  {flexRender(cell.column.columnDef.cell, cell.getContext())}
                </td>
              ))}
            </tr>
          ))}
          {rows.length === 0 && (
            <tr>
              <td colSpan={columns.length} className="px-3 py-8 text-center text-muted">
                {empty}
              </td>
            </tr>
          )}
        </tbody>
      </table>
    </div>
  );
}
